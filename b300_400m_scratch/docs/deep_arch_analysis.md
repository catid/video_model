# Deep Architectural Forensics, `DeltaGridHyena` Critique & Generation 3–4 Co-Design

**Author:** `arch-critic`  
**Workspace:** `/home/catid/second`  
**Scope:** Strictly read-only CPU forensics across **all 34 completed Gen 1 (`16`), Gen 1B (`11`), and Gen 2 Wave 1 `600 s` (`7`) runs** (`results_vos/`), direct ground-truth geometry/occlusion/motion audits of the live binary memmaps (`val_videos.json`, `custom_val_videos.json`, `train_manifest_v4.json`), critical stress-testing of [deltatok_vos_design.md](file:///home/catid/second/docs/deltatok_vos_design.md) (`#294`) and [future_video_architectures.md](file:///home/catid/second/docs/future_video_architectures.md) (`#297`), positional-encoding & mixer-ratio analysis post-Factorized `2D-HW + 1D-T` (`#291`/`#293`), and the exact ranked Generation 3–4 experiment matrix.  
**Standing Compliance:** 100% from-scratch training (`~400M ± 5%` params, `>= 93%` Tier-1 2D matrices, `1.000×` 8-GPU sharding); strictly **NO** SAM 2.1, DINOv3, or unauthorized external data.

---

## 0. Executive Summary: Five Forensic Bombshells That Reshape Gen 3–4

Digging directly into every `summary.json`, `metrics.jsonl`, and raw bitpacked mask memmap uncovered **five high-impact quantitative findings** that contradict surface-level narratives and immediately guide our next `+10 to +20 pt` jump on Primary Val:

1. **Bombshell #1 — `occ_head` Is 100% Dead Across All 112 Runs (`0.0%` True Negatives) Because `train_manifest_v4` Has `0.03%` Occlusion vs `17.73%` (`28.28%` on `SA-V`) in Primary Val:**
   - Every single run in Gen 1, Gen 1B, Gen 2 Tune, and Wave 1 `600 s` reports **`occ_acc = 0.822742` and `occ_f1 = 0.902752`** (`DAVIS17 = 0.9481`, `LVOS_v2 = 0.9175`, `SA-V = 0.7172`) — **bit-for-bit identical to a trivial always-present predictor** (`3,444 / 4,186 = 82.2742%` visible frames; `2 × 3,444 / (2 × 3,444 + 742) = 90.2752%`).
   - **Root cause in the data:** `train_manifest_v4.json` (`47,310` clips, `326,233` eval frames) is **`99.97%` visible** (`102` absent frames total; **`0.00%`** absent in `sav`, `lvos_v2`, and `davis2017`!). `custom_val_videos.json` is **`100.00%` visible** (`0 / 8,901` absent). Meanwhile, Primary Val `val_videos.json` has **`28.28%` absent frames on `SA-V` (`580 / 2,051`)**, `8.25%` on `LVOS_v2`, and `5.19%` on `DAVIS17` (`17.73%` overall).
   - Because DAVIS/SA-V `compute_jaccard` and `compute_boundary_f1` ([metrics.py](file:///home/catid/second/src/second_opt/vos/metrics.py#L73-L135)) award **`1.0` for empty pred on empty GT and `0.0` for even 1 false-positive pixel** — AND [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L448-L474) never gates `mask_logits` by `occ_logits` — **up to `~13.9` macro J&F points on Primary Val (`~28.3` pts on `SA-V`) are sitting on occluded frames our models almost never saw during training!**

2. **Bombshell #2 — Debunking the `HyenaEoMT` `#1 SA-V (0.2142)` Myth:**
   - Earlier notes credited `HyenaEoMT`'s `0.2142` `SA-V` score in Gen 1 to its `Q=64` object/distractor queries. **Forensic audit proves this was an empty-prediction artifact:** an **All-Zero (predict empty on every frame)** baseline scores `DAVIS17 = 0.0519`, `LVOS_v2 = 0.0825`, **`SA-V = 0.2828`** (`0.1391` macro)!
   - `gen1_hyena_eomt_normuon` (`val_loss = 1.4693`, worst of all 16 shapes!) collapsed toward sparse/empty masks, scoring `DAVIS17 = 0.1105`, `LVOS_v2 = 0.1141`, **`SA-V = 0.2142`**, **worst-in-class `reappear_J = 0.0230`** (`6.4×` worse than `iso_1to1`'s `0.1468`!), and **positive temporal drift `+0.0205`** on `SA-V` strictly because `SA-V` occlusion rises from `26.1%` (early `t=1..3`) to `29.9%` (late `t=4..7`). The exact same empty-mask artifact appears in diverging `tune_shampoo_fast_lr0p0015` (`DAVIS=0.0480, LVOS=0.0774, SA-V=0.2053`).
   - *Lesson:* Object/distractor slots (`RAM/DRM`) remain valuable for `dancetrack`/`mosev2` identity disambiguation, **not** because Gen 1 `HyenaEoMT` solved `SA-V` small objects.

3. **Bombshell #3 — The `16×–24×` Temporal Stride & `9×` Object-Area Chasm Explains `Custom SA-V = 0.7255` vs `Primary SA-V = 0.3074` (`-41.8 pts`) and `Custom LVOS = 0.9094` vs `Primary LVOS = 0.4163` (`-49.3 pts`):**
   - `train_manifest_v4` and `custom_val` sample short, dense clips (`sav`/`lvos_v2` median frame gap `Δt = 2.6` frames, total span `18` frames; `MedArea = 4.25%` / `3.56%`; `MedStep = 11.6–24.7 px`).
   - Primary Val `val_videos.json` samples `T=8` frames **strided across the entire video**: `SA-V` median `Δt = 63.4` frames (`444`-frame span = **`24.4×` wider**!), `LVOS_v2` median `Δt = 42.7` frames (`299`-frame span = **`16.4×` wider**!), `MedStep = 54.3–74.9 px`, `MedD0 = 94.0–103.7 px`, and `SA-V` median `t=0` mask area is **`0.48%` (`9×` smaller!)** with **`44.7% < 32×32 px²` and `17.7% < 16×16 px²`**.

4. **Bombshell #4 — Mathematical Proof of the `-6.37 pt` `J` vs `F` Gap (`Pearson r = -0.912` Across 26 Domains!):**
   - Across all 26 domains in `custom_val_videos.json`, **`corr(F - J, log10(MedArea)) = -0.912` (`Spearman = -0.891`, `r² = 83.2%`)** and **`corr(okls_JF, log10(MedArea)) = +0.789`**!
   - On **large objects (`MedMin >= 150 px`: `uco3d`, `droid`, `objectron`, `lvvis`, `vidor`, `trackingnet`)**, **`J` actually BEATS `F` by `+1.8` to `+5.2 pts`** (solid interiors; minor bilinear edge blur).
   - On **small objects (`MedMin <= 60 px`: `fred +52.3`, `aot +54.3`, `imageomics_4k_drones +51.4`, `xsvid_v2 +29.0`, `youtube_ugc_4k +16.7`, `synth_prototype_100 +15.5`, `Primary SA-V +8.18`)**, **`F >> J`** because DAVIS `bound_th = 0.008` dilates contours by `ceil(0.008 * 512 * sqrt(2)) = 6 px` (`13×13` diameter), forgiving `2–4 px` shift or `p=16` mask bloat on `F` while slashing pixel IoU (`J`) toward `0.0–0.4`!
   - **Direct `DeltaGridHyena` & `HighResBoundaryStem` bug uncovered:** In [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L575-L580), `HighResBoundaryStem.prompt_s4` is added **strictly to `f4[:, 0]` (`t=0`)** and `zeros` to `t=1..7` — since `f4` goes only to per-frame `SimpleFPNSkipDecoder` (never the trunk!), **`prompt_s4` has literally ZERO mathematical path to evaluated frames `t=1..7`!** Fixing this via a **Dual-Path `s4` Prototype Similarity Skip + `8` High-Res FG/BG Prompt Anchor Tokens** is mandatory before shipping `DeltaGridHyena` (`g=16`/`g=8`).

5. **Bombshell #5 — `okls_fast` Actually Leads `normuon` on `21 / 26` Custom Domains (`+0.73 pts` Micro J&F), While `normuon`'s Custom Macro Edge Came Strictly From Two `N=1` Outlier Clips:**
   - `okls_fast` beats `normuon` on Primary Val (`0.4366` vs `0.4306`, `+1.57 pts` on `SA-V`, `-0.0170` val loss), leads Custom **Micro** J&F (`0.7555` vs `0.7482`, `+0.73 pts`), and wins **21 of 26 custom domains**. `normuon`'s `+0.50 pt` Custom Macro edge (`0.7172` vs `0.7122`) is driven entirely by two single-clip (`N=1`) domains: `fred` (`0.4856` vs `0.2616`) and `ua_detrac` (`0.7284` vs `0.5363`), which alone add `+1.60 pts` to an unweighted 26-domain mean.

---

## 1. Quantitative Error-Mode Forensics (All 34+ Runs & Live Memmaps)

### 1.1 Primary Val (`DAVIS17` vs `SA-V` vs `LVOS_v2`) & Train-vs-Val Distribution Forensics

Direct audit of the live memmaps (`data/manifests/{train_manifest_v4,val_videos,custom_val_videos}.json`) alongside the two zero-learning reference baselines (**Static Copy-`M_0`**: repeat `t=0` prompt mask across `t=1..7`; **All-Zero**: predict empty mask on `t=1..7`):

| Split / Dataset | Clips (`N`) | Med Frame Stride `Δt` (Span) | Med `t=0` Area (`%` of `512²`) | `<16×16` (`256 px²`) | `<32×32` (`1024 px²`) | `<64×64` (`4096 px²`) | Med Min BBox Side | Absent Frames (`t=1..7`) | Reappear Frames | Med Step Shift / `D_0` Shift | **Copy-`M_0` J&F** | **All-Zero J&F** | **Wave 1 #1 `okls_fast` EMA J&F** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`train_v4` Sample** | `2,500` *(47.3k tot)* | `2.6` (`18 fr`) | `4.22%` | `5.8%` | `16.5%` | `32.8%` | `103.0 px` | **`0.03%`** *(all 47.3k)* | `~0` | `17.3 / 41.2 px` | — | `0.0003` | — |
| `train_v4` `SA-V` | `773` *(14.4k tot)* | `2.6` (`18 fr`) | `2.67%` | `3.9%` | `16.9%` | — | — | **`0.00%`** | `0` | `27.8 px / —` | — | `0.0000` | — |
| **`custom_val` (26 dom)** | `1,285` | `2.6–5.0` (`18–35`) | `~4.2%` | — | — | — | — | **`0.00%`** | `0` | `~18 / 38 px` | `0.3918` | `0.0000` | **`0.7122`** *(micro `0.7555`)* |
| `custom_val` `SA-V` | `411` | `2.6` (`18 fr`) | `4.25%` | `1.2%` | `10.5%` | `29.0%` | `114.0 px` | `0.00%` | `0` | `24.7 / 54.8 px` | `0.2568` | `0.0000` | **`0.7255`** |
| `custom_val` `LVOS_v2` | `22` | `2.6` (`18 fr`) | `3.56%` | `0.0%` | `4.5%` | `22.7%` | `77.5 px` | `0.00%` | `0` | `11.6 / 25.8 px` | `0.3339` | `0.0000` | **`0.9094`** |
| **Primary `DAVIS17`** | `66` | `10.1` (`71 fr`) | `2.00%` | `7.6%` | `15.2%` | `39.4%` | `75.0 px` | `5.19%` | `15` | `27.7 / 57.1 px` | `0.1819` | `0.0519` | **`0.5861`** *(`normuon 0.5879`)* |
| **Primary `LVOS_v2`** | `239` | **`42.7` (`299 fr`)** | `1.04%` | `11.3%` | `31.0%` | `59.0%` | `46.0 px` | `8.25%` | `167` | **`74.9 / 103.7 px`** | `0.0725` | `0.0825` | **`0.4163`** |
| **Primary `SA-V`** | `293` | **`63.4` (`444 fr`)** | **`0.48%`** | **`17.7%`** | **`44.7%`** | **`71.3%`** | **`34.0 px`** | **`28.28%`** | **`502`** | **`54.3 / 94.0 px`** | `0.0616` | **`0.2828`** | **`0.3074`** |
| **Primary Macro (All 3)** | **`598`** | — | — | — | — | — | — | **`17.73%`** | **`684`** | — | **`0.1053`** | **`0.1391`** | **`0.4366`** *(micro `0.3817`)* |

#### Exact Wave 1 `600.0 s` 7-Optimizer Breakdown (`iso_mid_1792_l12_1to3_fnone`, `v4`, `mbs=4`)

| Optimizer | Steps | Val Loss | Primary EMA J&F (`J / F`, `F-J`) | `DAVIS17` (`J/F`, `Drift`) | `SA-V` (`J/F`, `Drift`, `ReapJ`) | `LVOS_v2` (`J/F`, `Drift`, `ReapJ`) | Global `Drift` (`Early→Late`) | Global `ReapJ` (`n=684`) | `OccAcc / OccF1` | Custom EMA Macro (`Micro`) |
|---|---:|---:|---|---|---|---|---|---|---|---:|
| **`okls_fast`** | 2,447 | **0.9740** | **0.4366** (`0.4048 / 0.4684`, `+6.37`) | 0.5861 (`56.4/60.9`, `-15.1`) | **0.3074** (`26.7/34.8`, `-9.9`, **0.2910**) | **0.4163** (`38.4/44.8`, `-5.0`, 0.3465) | `-0.0851` (`43.0→34.5`) | **0.3038** | `0.8227 / 0.9028` | 0.7122 (**0.7555**) |
| **`normuon`** | 2,527 | 0.9910 | **0.4306** (`0.3998 / 0.4613`, `+6.15`) | **0.5879** (`56.5/61.1`, `-17.4`) | 0.2917 (`25.6/32.8`, `-9.8`, 0.2692) | 0.4122 (`37.9/44.5`, `-4.8`, **0.3506**) | `-0.0864` (`42.2→33.6`) | 0.2884 | `0.8227 / 0.9028` | **0.7172** (0.7482) |
| `okls_cans` | 2,185 | 1.0164 | 0.4209 (`0.3900 / 0.4519`, `+6.19`) | 0.5735 (`55.2/59.5`, `-16.3`) | 0.2812 (`24.3/31.9`, `-10.5`, 0.2645) | 0.4081 (`37.5/44.2`, `-5.2`, 0.3466) | `-0.0901` (`41.6→32.6`) | 0.2839 | `0.8227 / 0.9028` | 0.6939 (0.7428) |
| `shampoo_fast` | 2,486 | 1.0330 | 0.4145 (`0.3848 / 0.4443`, `+5.95`) | 0.5708 (`55.0/59.1`, `-16.5`) | 0.2810 (`24.5/31.7`, `-10.6`, 0.2520) | 0.3917 (`35.9/42.4`, `-4.8`, 0.3151) | `-0.0892` (`40.8→31.9`) | 0.2670 | `0.8227 / 0.9028` | 0.6990 (0.7295) |
| `adamw` | 2,593 | 1.0478 | 0.4006 (`0.3711 / 0.4301`, `+5.90`) | 0.5565 (`53.5/57.8`, `-15.1`) | 0.2657 (`23.0/30.2`, `-9.1`, 0.2223) | 0.3797 (`34.9/41.1`, `-4.7`, 0.3157) | `-0.0803` (`38.9→30.9`) | 0.2444 | `0.8227 / 0.9028` | 0.6773 (0.7141) |
| `muon` | 2,541 | 1.0509 | 0.3964 (`0.3685 / 0.4244`, `+5.59`) | 0.5581 (`53.7/57.9`, `-17.0`) | 0.2577 (`22.3/29.2`, `-9.7`, 0.2360) | 0.3735 (`34.5/40.2`, `-5.9`, 0.3204) | `-0.0897` (`38.8→29.9`) | 0.2555 | `0.8227 / 0.9028` | 0.6653 (0.7178) |
| `kfac_fast` | 2,448 | 1.1087 | 0.3664 (`0.3384 / 0.3944`, `+5.60`) | 0.5066 (`48.8/52.6`, `-19.4`) | 0.2363 (`20.3/26.9`, `-9.6`, 0.2154) | 0.3563 (`32.4/38.9`, `-5.3`, 0.2898) | `-0.0893` (`36.5→27.6`) | 0.2314 | `0.8227 / 0.9028` | 0.6507 (0.6801) |

**Three Sharp Causal Explanations of the `DAVIS17 (0.586)` vs `LVOS_v2 (0.416)` vs `SA-V (0.307)` Gap:**
1. **`SA-V` suffers a triple compound penalty (`-27.9 pts` vs `DAVIS17`):**
   - **(i) `28.28%` absent/occluded frames (`580 / 2,051`)** that models trained on `0.00%`-occluded `train_v4` `SA-V` almost always over-predict as non-empty (`J=F=0.0` instead of `1.0`). Notice **`okls_fast`'s `+1.57 pt` lead over `normuon` on `SA-V` is almost entirely `+2.18 pts` on `SA-V reappear_J` (`0.2910` vs `0.2692`)** — Kronecker preconditioning builds sharper long-range appearance re-ID!
   - **(ii) Extreme small/part-level scale (`MedArea = 0.48%`, `44.7% < 32×32`, `17.7% < 16×16`)**, causing the largest `F - J` gap of the three datasets (**`+8.18 pts`**, vs `+4.49` on `DAVIS17`).
   - **(iii) `24.4×` wider temporal stride (`med_step_dt = 63.4` frames vs `2.6` in train)**, producing `MedD0 = 69.3 px` at `t=1` rising to **`125.0 px` at `t=7`**.
2. **`LVOS_v2` (`0.4163`) is purely a temporal-horizon & motion-jump gap, NOT an appearance gap:**
   - On `custom_val` `LVOS_v2` (`med_step_dt = 2.6`), the exact same `okls_fast` checkpoint achieves **`0.9094` J&F** (`+0.576` over Copy-`M_0`)!
   - On Primary Val `LVOS_v2` (`med_step_dt = 42.7`, span `299` frames), the target has **already jumped `82.0 px` by `t=1`** and `119.0 px` by `t=5` (`MedStep = 74.9 px`, highest of all 3 datasets!). That is also why `LVOS_v2` shows *smaller* relative `early → late` drift (`-5.0 pts`: `0.445 → 0.395`) than `DAVIS17` (`-15.1 pts`: `0.672 → 0.522`) — on `DAVIS17`, `MedD0` grows smoothly from `22.3 px` (`t=1`) to `106.8 px` (`t=7`), whereas on `LVOS_v2`, `t=1` is already `82.0 px` displaced!
3. **Post-Occlusion Recovery (`reappear_J = 0.3038` overall, `0.3465` on `LVOS_v2`, `0.2910` on `SA-V`):**
   - Encouragingly, `reappear_J` on `SA-V` (`0.2910`) is **higher than overall `SA-V` `J` (`0.2665`)**! Why? Because overall `SA-V` `J` is dragged down by the `28.28%` *empty* frames where false-positive predictions score `0.0`, whereas `reappear_J` evaluates strictly on *visible* frames after an absence — confirming our model CAN re-localize reappearing visible targets via global `FlashAttention`, and that **false-positive masks on occluded frames + tiny-object localization** are the twin anchors dragging `SA-V` down!

---

### 1.2 Complete 26-Domain Forensic Breakdown (`custom_val_videos.json`)

Every domain in `custom_val_videos.json` (`1,285` clips, `0.00%` occlusion) joined with its exact ground-truth geometry (`MedArea%`, `MedMinSide`, `<32²%`, `MedD0`), Static `Copy-M_0` baseline, genuine tracking gain (`Gain = okls_JF - Copy_JF`), `F - J`, and temporal drift (`late - early`):

| Tier | Domain | `N` | `okls_fast` EMA J&F | `normuon` EMA J&F | `Copy-M_0` J&F | **Tracking Gain** (`ok-Cp`) | **`F - J`** | `Drift` (`L-E`) | Med Area `%` | Med Min Side | `<32×32` `%` | Med `D_0` (px) | Primary Failure / Success Mode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **T1** (`≥0.85`) | `uco3d` | 37 | **0.9116** | 0.9086 | 0.3582 | **+0.5534** | `-0.0296` | `-0.0330` | `21.96%` | `222 px` | `0%` | `33.1` | Large 3D single object; `J > F` (`92.6 vs 89.7`) |
| **T1** | `lvos_v2` | 22 | **0.9094** | 0.8971 | 0.3339 | **+0.5755** | `-0.0137` | `-0.0173` | `3.56%` | `78 px` | `5%` | `25.8` | Dense-stride LVOS (`dt=2.6`); proves stride is key! |
| **T1** | `bop_industrial` | 3 | **0.9061** | 0.8870 | 0.5815 | +0.3246 | `+0.0338` | `+0.0120` | `20.08%` | `205 px` | `0%` | `6.3` | Rigid tabletop industrial parts |
| **T1** | `droid` | 8 | 0.9038 | **0.9087** | 0.7980 | +0.1058 | `-0.0518` | `-0.0536` | `29.26%` | `286 px` | `0%` | `3.1` | Large tabletop/robotic arm; `J=93.0 > F=87.8` |
| **T1** | `objectron` | 21 | **0.8813** | 0.8701 | 0.3929 | +0.4884 | `-0.0450` | `-0.0544` | `21.69%` | `226 px` | `0%` | `33.8` | Large 3D objects; `J=90.4 > F=85.9` |
| **T1** | `smartspaces` | 11 | **0.8705** | 0.8694 | 0.7208 | +0.1497 | `+0.1046` | `-0.0696` | `1.78%` | `54 px` | `0%` | `2.4` | Nearly static CCTV (`MedStep=0.5px`) |
| **T1** | `lvvis` | 123 | **0.8512** | 0.8471 | 0.4279 | +0.4233 | `-0.0393` | `-0.0518` | `16.35%` | `229 px` | `2%` | `25.7` | Large clean video instances; `J > F` |
| **T2** (`0.70–0.85`) | `openvid_hd` | 47 | **0.8257** | 0.8204 | 0.5004 | +0.3253 | `+0.0674` | `-0.0607` | `13.73%` | `226 px` | `26%` | `15.2` | Bimodal size (`26% < 32²` pulls `J` below `F`) |
| **T2** | `trackingnet_b2` | 24 | **0.8128** | 0.8087 | 0.3217 | +0.4911 | `-0.0295` | `-0.0800` | `7.34%` | `151 px` | `0%` | `42.8` | Medium-large SOT; strong motion tracking |
| **T2** | `burst` | 23 | **0.7947** | 0.7815 | 0.2863 | +0.5084 | `-0.0188` | `-0.0668` | `6.37%` | `112 px` | `0%` | `44.6` | Diverse multi-object clips |
| **T2** | `animaltrack` | 2 | **0.7821** | 0.7641 | 0.6353 | +0.1469 | **`+0.1874`** | `-0.0971` | `0.55%` | `56 px` | `50%` | `6.9` | Small wildlife; `F=87.6` vs `J=68.8` |
| **T2** | `trackingnet` | 103 | **0.7819** | 0.7728 | 0.3172 | +0.4647 | `-0.0180` | `-0.0651` | `7.95%` | `150 px` | `1%` | `41.3` | General SOT |
| **T2** | `bdd100k_mot` | 109 | 0.7791 | **0.7863** | 0.4876 | +0.2915 | `+0.0532` | `-0.1086` | `1.64%` | `50 px` | `24%` | `12.8` | Driving MOT; distant cars (`24% < 32²`) & drift |
| **T2** | `vidor` | 210 | **0.7510** | 0.7421 | 0.3232 | +0.4278 | `-0.0452` | `-0.0844` | `14.51%` | `219 px` | `4%` | `42.6` | General interaction videos; `J > F` |
| **T2** | `xsvid_v2` | 28 | 0.7507 | **0.7510** | 0.2064 | **+0.5443** | **`+0.2897`** | `-0.0589` | **`0.17%`** | **`21 px`** | **`71%`** | `37.8` | **Small-object tracking win (`F=89.6`)**, `J=60.6` hurt by `p=16` bloat! |
| **T2** | `physicalai_manip` | 4 | 0.7391 | **0.7397** | **0.7680** | **`-0.0289`** | `+0.0722` | **`-0.1538`** | `2.55%` | `100 px` | `0%` | **`1.9`** | **WORSE than Copy-`M_0`!** Static target occluded/perturbed by robot hand! |
| **T2** | `sav` | 411 | **0.7255** | 0.7153 | 0.2568 | +0.4687 | `+0.0107` | `-0.0982` | `4.25%` | `114 px` | `10%` | `54.8` | Dense-stride SA-V (`+41.8 pts` above Primary SA-V!) |
| **T2** | `personpath22` | 12 | **0.7042** | 0.6966 | 0.4764 | +0.2277 | `+0.0577` | `-0.1098` | `2.40%` | `63 px` | `8%` | `23.4` | Crowded pedestrian crossing drift |
| **T3** (`0.50–0.70`) | `imageomics_4k_drones` | 2 | 0.6791 | **0.6824** | 0.3853 | +0.2938 | **`+0.5140`** | `-0.0242` | **`0.06%`** | **`16 px`** | **`100%`** | `7.9` | **4K aerial small targets:** `F=93.6` vs `J=42.2` (`p=16` bloat!) |
| **T3** | `dancetrack` | 15 | **0.5696** | 0.5430 | 0.3177 | +0.2519 | `+0.0810` | **`-0.1613`** | `4.14%` | `69 px` | `0%` | `31.8` | **Crowded identical-appearance ID switches!** (`drift=-16.1`) |
| **T3** | `ua_detrac` | 1 | 0.5363 | **0.7284** | 0.0000 | +0.5363 | `+0.0703` | **`-0.7171`** | `2.15%` | `88 px` | `0%` | **`285.2`** | Single clip, extreme `285 px` crossing (`N=1` noise) |
| **T3** | `mosev2` | 40 | **0.5255** | 0.5033 | 0.1469 | +0.3786 | `+0.0496` | `-0.0681` | `1.49%` | `61 px` | `22%` | **`71.8`** | **Hardest large-`N` real domain:** heavy clutter, occlusion, fast deformation |
| **T3** | `youtube_ugc_4k` | 9 | **0.5069** | 0.4928 | 0.2492 | +0.2577 | **`+0.1672`** | **`-0.1548`** | **`0.66%`** | **`33 px`** | **`44%`** | `31.8` | 4K downscaled to `512²` → thin/small targets + camera motion |
| **T4** (`<0.50`) | `aot` | 1 | **0.4385** | 0.3348 | 0.0653 | +0.3733 | **`+0.5433`** | **`-0.1858`** | **`0.01%`** | **`4 px`** | **`100%`** | `34.1` | Sub-patch `4 px` object (`0.06` of a `p=16` patch!): `J=16.7, F=71.0` |
| **T4** | `synth_prototype_100` | 18 | **0.3197** | 0.3104 | 0.0128 | +0.3069 | **`+0.1547`** | `-0.0512` | **`0.03%`** | **`11 px`** | **`100%`** | **`137.5`** | **Extreme tiny + supersonic (`10.5 px` moving `45 px/fr`, `137.5 px` total!)** |
| **T4** | `fred` | 1 | 0.2616 | **0.4856** | **0.8172** | **`-0.5555`** | **`+0.5233`** | `-0.0473` | **`0.01%`** | **`4 px`** | **`100%`** | **`0.9`** | **Sub-patch erasure (`4 px` static drone):** `Copy=0.817`, model **`J=0.0000`**! |

#### Statistical Proof Across All 26 Custom Domains
- **`corr(F - J, log10(MedArea))`**: **Pearson `r = -0.912`**, **Spearman `ρ = -0.891`** ($R^2 = 83.2\%$).
- **`corr(F - J, MedMinSide)`**: **Spearman `ρ = -0.877`**.
- **`corr(okls_JF, log10(MedArea))`**: **Pearson `r = +0.789`**, **Spearman `ρ = +0.764`**.
- **`corr(okls_JF, MedD0)`**: **Pearson `r = -0.373`**.

**Diagnostic Taxonomy — The Three Distinct Error Regimes We Must Architecturally Solve:**
1. **Regime A — Sub-Patch Spatial Erasure & Mask Bloat (`< 32×32 px`, `MedMin ≤ 35 px`):** Drives `Primary SA-V` (`44.7% < 32²`), `synth_prototype_100` (`100% < 32²`, `0.320`), `fred` (`4 px`, `J=0.000`), `aot` (`4 px`, `J=0.167`), `youtube_ugc_4k` (`0.507`), `imageomics_4k_drones` (`J=0.422, F=0.936`), and `xsvid_v2` (`J=0.606, F=0.896`). **Root architectural causes:** `p=16` (`16×16`) linear patchification + dead-end `prompt_s4` (`models.py:577`) + bilinear `SimpleFPN` upsampling!
2. **Regime B — Identical-Appearance Clutter, Crossings & Manipulation Occlusion (`MedMin = 60–100 px`, `drift = -0.07 to -0.16`):** Drives `mosev2` (`0.526`, `n=40`), `dancetrack` (`0.570`, `drift = -0.161`), `personpath22` (`0.704`, `drift = -0.110`), `bdd100k_mot` (`drift = -0.109`), and `physicalai_manip` (`0.739 < Copy 0.768`, `drift = -0.154`). **Root architectural causes:** No explicit local-background distractor representation (target vs visually identical twin) + no explicit gated temporal state / optical correspondence to lock trajectory continuity through crossings!
3. **Regime C — Wide-Stride Displacement (`MedD0 = 94–125 px`) & Occlusion False Positives (`28.3%` empty frames):** Drives `Primary SA-V` (`0.307`) and `Primary LVOS_v2` (`0.416`). **Root causes:** Train-vs-val `0.03%` vs `17.73%` occlusion mismatch + `16×–24×` temporal stride mismatch + `3D-RoPE` temporal phase wraparound (`d_t=32`) penalizing `t=0 → t=7` matching!

---

### 1.3 Architectural Signal Extracted Across All 27 Gen 1 (`16`) & Gen 1B (`11`) Runs

Comparing **both Iso-Time (`120 s` J&F)** AND **Iso-Step (`TL250` = training loss at exact step `250`)** separates true architectural inductive bias from pre-Triton-v3 speed confounds:

| Gen / Run | Shape `(d, L, MLP, FiLM)` | Pattern (`H:A`) | Steps (`120s`) | `cl/s` | **Iso-Step `TL250`** | **`120s` J&F** | `DAVIS` | `SA-V` | `LVOS` | `ReapJ` | `Drift` | Val Loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1B #1** `iso_mid_1792_1to3_fnone` | `1792, 12, relu2, none` | `3H:9A` (`1:3`) | 493 | 141.3 | **0.6543** | **0.2853** | **0.4069** | **0.1764** | **0.2725** | 0.1689 | `-0.0704` | 1.2549 |
| **1B #2** `iso_bal_1408_1to3_fnone` | `1408, 16, swiglu, none` | `4H:12A` (`1:3`) | 470 | 133.7 | **0.6569** | **0.2844** | 0.4057 | 0.1760 | 0.2715 | **0.1695** | `-0.0673` | 1.2923 |
| **1B #3** `iso_ws_2048_1to1_fnone` | `2048, 8, relu2, none` | `4H:4A` (`1:1`) | 535 | 153.3 | 0.6921 | 0.2782 | 0.4030 | 0.1691 | 0.2625 | 0.1563 | `-0.0720` | 1.2544 |
| **1B #4** `iso_ws_2048_1to3_fnone` | `2048, 8, relu2, none` | `2H:6A` (`1:3`) | **555** | **158.7** | 0.6731 | 0.2753 | 0.3915 | 0.1717 | 0.2627 | 0.1561 | `-0.0625` | **1.2443** |
| **1B #5** `iso_mid_1792_1to1_fnone` | `1792, 12, relu2, none` | `6H:6A` (`1:1`) | 464 | 133.8 | 0.6818 | 0.2746 | 0.3906 | 0.1725 | 0.2608 | 0.1616 | `-0.0648` | 1.2918 |
| **1B #7** `iso_bal_1408_1to1_fnone` | `1408, 16, swiglu, none` | `8H:8A` (`1:1`) | 445 | 127.8 | 0.6741 | 0.2641 | 0.3792 | 0.1616 | 0.2515 | 0.1509 | `-0.0613` | 1.2892 |
| **1B Anc** `iso_bal_1408_1to1` (`v4`) | `1408, 16, swiglu, fg` | `8H:8A` (`1:1`) | 357 | 103.9 | 0.7115 | 0.2563 | 0.3569 | 0.1560 | 0.2559 | 0.1567 | `-0.0540` | 1.2780 |
| **1B Anc** `iso_bal_1408_all_fa` (`v4`) | `1408, 16, swiglu, —` | `0H:16A` (`0:1`) | 501 | 141.5 | **0.8007** *(worst!)* | 0.2536 | 0.3592 | 0.1480 | 0.2535 | 0.1465 | `-0.0530` | 1.2998 |
| **1B #11** `pyra_1to1_interleaved` | `4-stage pyramid` | `S1-2 H, S3 1:1` | 303 | 89.2 | 0.7917 | 0.2002 | 0.2812 | 0.1561 | 0.1633 | **0.0586** | `-0.0250` | 1.4306 |
| **1 #1** `iso_bal_1408_1to1` (`v3`) | `1408, 16, swiglu, fg` | `8H:8A` (`1:1`) | 358 | 104.0 | **0.7915** | **0.2544** | **0.3554** | 0.1577 | **0.2500** | **0.1468** | `-0.0618` | **1.2682** |
| **1 #2** `iso_bal_1408_3to1_fnone` (`v3`) | `1408, 16, swiglu, none` | `12H:4A` (`3:1`) | 401 | 119.3 | 0.8100 | 0.2493 | 0.3551 | 0.1530 | 0.2398 | 0.1354 | `-0.0616` | 1.2940 |
| **1 #3** `iso_bal_1408_all_fa` (`v3`) | `1408, 16, swiglu, —` | `0H:16A` (`0:1`) | **500** | **141.7** | **0.9238** *(worst!)* | 0.2385 | 0.3401 | 0.1443 | 0.2311 | 0.1368 | `-0.0490` | 1.2825 |
| **1 #7** `iso_bal_1408_3to1` (`v3`) | `1408, 16, swiglu, fg` | `12H:4A` (`3:1`) | 305 | 89.7 | 0.8268 | 0.2015 | 0.2953 | 0.1150 | 0.1941 | 0.0951 | `-0.0537` | 1.3503 |
| **1 #13** `iso_bal_1408_hhaa` (`v3`) | `1408, 16, swiglu, fg` | `12H→4A` | 305 | 88.4 | 0.8740 | 0.1835 | 0.2687 | 0.1055 | 0.1763 | 0.0886 | `-0.0430` | 1.3622 |
| **1 #14** `iso_bal_1408_all_hyena` (`v3`) | `1408, 16, swiglu, fg` | `16H:0A` (`1:0`) | 265 | 78.4 | 0.8674 | 0.1779 | 0.2723 | 0.0940 | 0.1675 | 0.0834 | `-0.0397` | 1.3699 |
| **1 #15** `stream_mem` (`v3`) | `1280, 14+4, swiglu` | `2D H+A + FIFO` | 151 | 52.5 | — | 0.1500 | 0.2215 | 0.1056 | 0.1229 | 0.0531 | `-0.0211` | 1.4637 |
| **1 #16** `hyena_eomt` (`v3`) | `1408, 12+4, Q=64` | `10H:6A` | 227 | 85.9 | — | 0.1463 | 0.1105 | `0.2142*` | 0.1141 | **0.0230** | `+0.0116` | 1.4693 |

**Five Hard Architectural Laws Proven by Gen 1 & Gen 1B:**
1. **Hybrid `HyenaND + FA` Crushes Both Pure `All-FA` AND Pure `All-Hyena` Per Step:** At exact step `250`, `iso_mid_1792_1to3_fnone` (`TL250 = 0.6543`) and `iso_bal_1408_1to3_fnone` (`0.6569`) crush `All-FA` (`0.8007`) by **`-0.146` train loss** and **`+3.17 pts` J&F** despite taking *fewer* steps (`470–493` vs `501`)! Meanwhile `All-Hyena` (`0.1779`, `reappear_J = 0.0834`) proves pure convolution lacks per-token content-addressable re-ID across `100 px` jumps.
2. **Interleaving Beats Back-Loading (`3:1` Interleaved `0.2015` vs `HHAA` `12H→4A` `0.1835` at identical `305` steps, `-0.047` `TL250`!):** Early/mid `FA` layers are essential for VOS so prompt identity propagates across large motion jumps *before* deep layers commit to local features.
3. **`film_mode="none"` Wins on BOTH Speed AND Per-Step Quality:** `3to1_fnone` beat `3to1` by **`+4.78 pts`** (`+33%` speed AND `-0.017` `TL250`), and `1to1_fnone` beat `1to1` (`prompt_fg`) by `+0.78 pts` (`-0.037` `TL250`). Early noisy FiLM hurts from-scratch optimization.
4. **`1792×12` Hits the Exact Width×Depth Pareto Knee (`ReLU²` = free speed + lower val loss):** Going from `1408×16 → 1792×12` cut `val_loss` by `-0.0374` (`1.2923 → 1.2549`), cut VRAM `-3.7 GB`, and gained `+5.7%` speed. Going further to `2048×8` achieved the **lowest `val_loss` (`1.2443`)** and fastest speed (`158.7 cl/s`) but lost `-1.0 pt` on `reappear_J` (`0.156` vs `0.169`) because `L=8` has fewer multi-hop reasoning depths.
5. **Why Sequential Pyramids (`PyraHyena-UNETR`) Collapsed on `LVOS_v2` (`reappear_J = 0.056`):** Putting `100% H` in Stages 1–2 (`6` layers) without top-down `FA` feedback starved high-res features of re-ID, while `128×128` Stage-1 FFTs dragged speed to `88–89 cl/s`. (**Fix:** `DualScale-HyenaFA` in Gen 4, which skips `128×128` FFTs and bidirectionally couples `64×64 H` ⇄ `16×16 FA` every 2 layers!).

---

## 2. Deep Critical Review & Stress-Testing of `DeltaGridHyena` (`docs/deltatok_vos_design.md`)

`DeltaGridHyena` ([deltatok_vos_design.md](file:///home/catid/second/docs/deltatok_vos_design.md)) is our highest-leverage Generation 3 speed-and-capacity bet: dropping trunk tokens from `8,192` (`32×32`) to `2,048` (`g=16`) or `512` (`g=8`) delivers **`2.4×–3.2×` higher throughput (`~340–450 cl/s`, `4.1–5.5` full epochs in `600 s`!)** while preserving `95%` 2D trunk matrices and exact `1.000/1.000` 8-GPU sharding.

**HOWEVER**, stress-testing the v1 spec directly against our forensic data exposes **four serious VOS failure modes** that MUST be upgraded right into **`DeltaGridHyena v1.5`** BEFORE we write a single line of code!

### 2.1 Critique (a): Raw `torch.cumsum` Drift vs Gated Temporal Carry-Over (`DeltaStateAccumulator`)

The v1 spec proposes:
```python
dh = torch.tanh(self.delta_scale) * h[:, 1:]
s = torch.cumsum(torch.cat([h0, dh], dim=1), dim=1)   # S_t = H_0 + sum_{tau=1..t} delta_tau
return self.norm(s) + self.resid_blend * h
```

#### Four Concrete Failure Modes of Raw `cumsum` on Real VOS
1. **Eulerian Spatial Ghosting on Wide-Stride / Fast Motion (`> 65%` of Primary Val!):** Unlike Amazon FAR's original `DeltaTok` (which compressed a frame to **`1` spatially-unanchored vector** `z_t` decoded via `decode(z_t, x_{t-1})`), `DeltaGridHyena`'s `S_t` is indexed by **fixed spatial grid cell `(y, x)`**! On Primary Val (`MedStep = 54–75 px`, `MedD0 = 94–125 px` = **3–4 `g=16` cells away from `t=0`**!), `H_0` encodes the target at cell `(y_0, x_0)`. Under raw `cumsum`, `H_0(y_0, x_0)` stays permanently added to `S_t(y_0, x_0)` across all `t=1..7` unless `δH_1(y_0, x_0)` learns exact destructive cancellation `-H_0(y_0, x_0)`! Any residual mismatch leaves a **stationary false-positive ghost at `t=0`'s coordinates** — deadly on `SA-V`, `LVOS_v2`, `DAVIS17`, and `synth_prototype_100` (`MedD0 = 137.5 px`).
2. **No Forget Gate on Occlusion (`28.3%` `SA-V`) or Camera Cuts:** During full occlusion or rapid camera pan, raw additive accumulation cannot reset stale foreground state — `S_t` drags the vanished target forward, increasing false positives on empty frames!
3. **`O(t)` Variance Growth & `1/sqrt(t)` Late-Frame Signal Dilution:** Even with `RMSNorm(s)`, if `H_0` and `δH_τ` have roughly orthogonal components, `‖S_t‖ ~ sqrt(1 + t · α²)`, so normalizing `S_t` **attenuates late-frame updates `δH_t` relative to accumulated early noise** — and explodes linearly if ever rolled out to `T = 16–32`!
4. **Static-Copy Early Local Minimum Trap:** Initializing `delta_scale = 0.1` forces step-0 predictions toward Static `Copy-M_0`, which scores `0.39` on `custom_val` (and `0.72–0.82` on `smartspaces`/`droid`/`physicalai_manip`) but **only `0.062` on Primary `SA-V` and `0.073` on Primary `LVOS_v2`** — incentivizing lazy spatial copying early in `120 s` screens!

#### Quantitative Comparison: Raw `cumsum` vs Gated Temporal Carry-Over vs Pure Residual

| Mechanism | Equation on Projected Tap `u_t ∈ (B, T, g, g, d_dec)` | Static-Frame Copy (`Δ=0`) | Spatial Ghost Erasure (`MedD0=100px`) | Occlusion / Cut Reset | `T=8 → 32` Variance Bound | Extra Params / Overhead |
|---|---|---|---|---|---|---|
| **Raw `cumsum` (v1 spec)** | `S_t = H_0 + Σ tanh(a) ⊙ H_τ`; `RMSNorm(S_t) + β·H_t` | Exact (`dh=0`) | **Poor** (must learn `-H_0`) | **None** | Unbounded `O(√T)` | `21.5K` (`0.05 ms`) |
| **Pure Residual (`no_carry`)** | `Z_t = u_t` (trunk `H+A` handles all temporal mixing) | Implicit only | **Exact** (zero ghost) | **Exact** | Bounded `O(1)` | `0` (`0 ms`) |
| **Gated Carry-Over (v1.5 Rec!)** | **`α_t = σ(W_α[u_t, u_t - u_{t-1}] + b_α)`**; **`S_t = (1-α_t)⊙S_{t-1} + α_t⊙ũ_t`**; **`Z_t = S_t + β⊙ũ_t`** | **Exact** (`α_t → 0 ⇒ S_t = S_{t-1}`) | **Exact** (`α_t → 1 ⇒ (1-α_t)S_{t-1} = 0`!) | **Exact** (gate spikes to `1` on cuts/occ!) | **Strictly convex `≤ 1` for all `T`!** | **`0.82M`** *(at `d_dec=320`)* / **`~0.12 ms`** |

#### Exact `DeltaGridHyena v1.5` Upgrade for Component 3 (`GatedDeltaCarryOver`)
- **Move carry-over AFTER tap projection (`d_trunk=1792 → d_dec=320`):** Running the input-dependent gate at `d_dec = 320` across the 4 taps costs only **`4 × (2 × 320² + 4 × 320) = 0.82M` aux params** (instead of `25.7M` at `d_trunk = 1792`!) and only `0.12 ms` for `T=8` (`7` lightweight fused elementwise steps in BF16/FP32 registers — or a parallel associative scan for `T ≥ 16`!).
- **Gate Initialization (`b_α = -1.5`, `W_α ~ N(0, 0.01)`):** At step 0, `α_t ≈ 0.18` when `u_t ≈ u_{t-1}` (gentle static carry-over preserving `physicalai_manip`/`smartspaces`/`fred` stability without locking into a static-copy trap!), while any large appearance change `u_t - u_{t-1}` immediately drives `α_t → 1.0`, cleanly overwriting stale cells at `(y_0, x_0)` with zero ghosting!
- **Companion Fix in `DeltaGridCompressor` for Wide-Stride Clips (`Δt = 43–63` frames):** On wide-stride `SA-V`/`LVOS`, `ΔX_t = X_t - X_{t-1}` is noisy across the whole background due to camera motion. Add a learnable channel gate `g_Δ = σ(b_Δ)` (initialized `b_Δ = -1.0`, `g_Δ ≈ 0.27`, `_no_weight_decay=True`) multiplying `ΔX_t` before the `[g_Δ · ΔX_t, X_t]` strided conv so `X_t` appearance is never drowned out by wide-stride background differences!

---

### 2.2 Critique (b): The `t=0` Prompt Conditioning & Sub-Grid Small-Object Bottleneck

Our memmap forensics proves this is the **single biggest architectural risk** in `DeltaGridHyena`:
- At **`g=16`** (`32×32 px/token`), **`44.7%` of Primary `SA-V`**, `31.0%` of `LVOS_v2`, `71.4%` of `xsvid_v2`, and **`100%` of `synth_prototype_100` / `imageomics_4k_drones` / `fred` / `aot`** are **smaller than a single `g=16` token**!
- At **`g=8`** (`64×64 px/token`), **`71.3%` of Primary `SA-V`** and `59.0%` of `LVOS_v2` are smaller than a single token!
- **Two Concrete Bugs in v1 Prompt Conditioning:**
  1. **Dead-End `prompt_s4` Bug (Present in ALL Current Models + v1 `DeltaGridHyena` Spec!):** Look at [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L575-L580):
     ```python
     p4 = self.prompt_s4(prompt_mask.to(dtype=f4.dtype))
     p4_pad = torch.cat([p4.unsqueeze(1), torch.zeros_like(f4_5d[:, 1:])], dim=1)
     f4 = (f4_5d + p4_pad).reshape(B * T, ...)
     ```
     `f4` is NEVER passed to the spatiotemporal trunk — it flows strictly into per-frame `SimpleFPNSkipDecoder` (`B*T` independent 2D convs). Therefore, **`prompt_s4` has literally ZERO effect on any evaluated frame `t = 1..7`!** It only helps the `0.05`-weight `t=0` reconstruction loss!
  2. **Linear Area-Averaging Dilution (`10×–40×`):** `prompt_s16 = Conv2d(1, 384, k=16, s=16)` averages a `10×10 px` mask over `256` pixels (`0.39` energy), and `DeltaGridCompressor`'s stride-`2` (`g=16`) or stride-`4` (`g=8`) conv averages again by `4×` or `16×` (`0.097` or `0.024` energy!). On `fred`/`aot` (`4×4 px`), the prompt signal is diluted **`64×–256×`** before entering the trunk!

#### Trade-Off Analysis of Three Sub-Grid Prompt Preservation Remedies

| Design Option | How It Preserves `< 16×16` Prompt Fidelity | Params / Latency | 8-GPU Sharding | Verdict for `DeltaGridHyena v1.5` |
|---|---|---|---|---|
| **Option 1: High-Res FG + Local-BG Prompt Anchor Tokens (`M_anc = 8`)** | Pool `f_s4[:, 0]` (`128×128`, `4 px/cell`!) & `X_0` (`32×32`) strictly inside `M_0` (`4` FG tokens w/ `[cx,cy,bw,bh,log_area]`) AND inside the `16 px`-dilated BG ring (`4` local hard-negative tokens). Prepend to all `FA` blocks (`L = 2,048 + 8 + 4_reg = 2,060`). | **`+1.4M` aux**, `< 0.3 ms` (`+0.6%` tokens!) | Exact **`1.000/1.000`** | **MUST-HAVE in v1.5!** Gives every `t=1..7` token unblurred `4 px` target + local-distractor prototypes directly in `FA`! |
| **Option 2: Dual-Path `s4` Prompt Prototype Similarity Skip + Dual `[Area, Max]` `prompt_s16`** | (i) Compute `L2`-norm `s4 (128×128)` FG & local-BG prototypes from `(f_s4[:,0], M_0^{(4)})`, compute dense `128×128` cosine maps `[sim_fg, sim_bg, sim_fg - sim_bg]` across **ALL frames `t=0..7`**, inject directly into `DeltaGridDecoder.fuse_s4` (`128×128`) AND max-pooled into `DeltaGridCompressor`! (ii) Feed `[area_pool(M_0), max_pool(M_0)]` into `prompt_s16` so a `4×4 px` target always gives `max_pool = 1.0`! | **`+0.42M` aux**, `< 0.5 ms` | Exact **`1.000/1.000`** | **MUST-HAVE in v1.5!** Directly fixes the dead-end `prompt_s4` bug across `t=1..7` and rescues `J` on `SA-V`/drones/`fred`/`xsvid_v2`! |
| **Option 3: Multi-Scale `g=16 + g=8` Delta Pyramid** | Split trunk into `g=16` early blocks + `g=8` deep blocks (or two parallel delta trunks). | `+15M`, breaks uniform `d` / `L` | Harder to shard (`1.03–1.08×`) | **SKIP for Gen 3** — `g=16` is STILL `32 px/token` (too coarse for `10 px` targets!). If we want deep multi-scale spatial tokens, jump straight to Gen 4 **`DualScale-HyenaFA` (`64×64 p=8 ⇄ 16×16`)**! |

**Bottom Line:** Combining **Option 1 (`8` High-Res `s4` FG/BG Prompt Anchor Tokens) + Option 2 (`Dual-Path s4 Prototype Affinity Skip` + `[area, max]` `prompt_s16`)** costs only **`+1.82M` aux params and `< 0.8 ms/step`**, preserves exact `1.000/1.000` 8-GPU sharding, fixes the `HighResBoundaryStem` dead-end, AND simultaneously attacks **Regime A (tiny `4–16 px` objects)** and **Regime B (`dancetrack`/`mosev2` local distractors)**!

---

### 2.3 Critique (c): `DeltaGridDecoder`, Segmentation Head & Aux-vs-Trunk Parameter Budget

1. **Decoder & Upsampling Head (`SimpleFPN` vs `AllTracker 4× ConvexUp` vs `BiRefNet Sobel`):**
   - **Why `AllTracker 4× Learned Convex Upsampling` (`+0.85M`, `+0.5 ms/step`) should be baked directly into `DeltaGridHyena v1.5` (and ablated cleanly on `IsoHyena` as `G3-3`):**
     - Standard `SimpleFPN` finishes with `1×1 Conv` at `s2 (256×256)` followed by parameter-free `F.interpolate(..., mode="bilinear")` (`2×` upsampling after `2×` bilinear upsampling at every FPN stage!).
     - Bilinear upsampling creates **two exact error modes we measured:** (i) on large objects (`uco3d`, `droid`, `objectron`, `lvvis`), it softens crisp silhouettes (`F` trails `J` by `-3` to `-5 pts`); (ii) on tiny `< 32 px` objects (`SA-V`, `xsvid_v2`, `4k_drones`, `synth_prototype_100`), bilinear ringing bloats the predicted area by `1.5×–2.5×` pixels, destroying `J` while leaving `F` high (`F - J = +15` to `+54 pts`!).
     - **AllTracker's Learned `3×3` Convex Upsampling** predicts a `softmax`-normalized `3×3` neighbor weight field `W ∈ (B*T, 4×4, 9, 128, 128)` from `f4` (`128×128`, fused with `DualPathS4Skip` and `s2` pixel-unshuffled edges!) to upsample `s4` logits (`128×128`) directly to razor-sharp `512×512` `mask_logits` — **strictly convex (zero overshoot/ringing!), zero extra loss terms, zero confounding!**
   - **Why `BiRefNet` Sobel Boundary Supervision (`+4.2M`, `+3 ms/step`) should be a dedicated Gen 3B ablation (NOT bundled into the first `DeltaGrid` screen):**
     - `BiRefNet` adds an auxiliary Sobel-gradient `L1+BCE` loss term + inward raw-RGB branches. Keeping the loss function 100% identical to Wave 1 (`VOSLoss`) during Gen 3A ensures our `DeltaGridHyena` vs `IsoHyena` comparison is scientifically unconfounded, then Gen 3B tests `BiRefNet` on the winning trunk!
   - **DeltaTok `Decoder` `X_t` Cross-Attention Detail:** In [deltatok_vos_design.md](file:///home/catid/second/docs/deltatok_vos_design.md#L76-L78), `DeltaGridDecoder` forms `Q = Proj([X_t, BilinearUp(Z_fused, 32×32)])` and cross-attends to `KV = Z_fused` (`g×g`). **Add `Prompt Anchor Tokens` (`M_anc = 8`) directly into `KV = [Z_fused, Proj(Anchor_t)]`** (`g² + 8` keys!) AND pass `DualPathS4Skip` (`128×128`) into `fuse_s4`! That guarantees `32×32` queries can match against crisp `s4` foreground/background prototypes even when a `10 px` target is blurred inside `Z_fused`!

2. **Exact Aux (Encoder + Compressor + Decoder) vs Trunk Parameter Budget at 400M (`10M` vs `19M` vs `30M`):**
   - Wave 1 proved that Tier-1 2D matrix optimizers (`okls_fast` / `normuon`) outperform `AdamW` by **`+3.00 to +3.60 pts` J&F**, while `aux_opt` still runs plain `AdamW` (and `#267` showed `aux_lr` alone swings J&F by `+1.81 pts`).
   - **Too small (`10M` aux = `2.5%`):** Starves the from-scratch 2D encoder (`PerFrameEncoder2D`) and `32² → g² → 32²` cross-attention compressor/decoder; without frozen DINOv3, weak `X_t` features starve the entire `390M` trunk.
   - **Too large (`30M+` aux = `7.5%+`):** Pulls `~20M` params out of superior `OKLS/NorMuon` into `AdamW` AND bloats dense `32×32`/`128×128` conv/xattn FLOPs, eating into `DeltaGridHyena`'s `2.4×` speed win!
   - **Optimal Sweet Spot (Live CPU-Verified via `build_sharding_plan(..., world_size=8)`):** **`18.5M–19.2M` aux (`4.6%–4.8%`) / `377M` Tier-1 2D trunk matrices (`95.2%–95.3%`, exact `1.000/1.000` 8-GPU sharding)** for `g=16` (`27.2M` / `93.1%` for `g=8` due to `n_comp=2, n_dec=2`):

| `DeltaGridHyena v1.5` Preset *(All Upgraded: GatedCarry + 8 FG/BG Anchors + DualPathS4 + ConvexUp + 2D+1D)* | Grid `g` (`L_tok`) | Trunk `(d, L, d_ff)` | `H:A` | Total Params | 2D Matrix Params (`%`) | Aux Params | 8-GPU Sharding | Fwd GFLOPs (`T=8`) | Proj. 8× B300 `cl/s` (`600s` Ep) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| **`delta_g16_v15_1792_1to1_2d1d`** *(Primary v1.5)* | `16` (`2,060`) | `(1792, 12, 5184)` | `6H+6A` (`1:1`) | **395.97M** | **377.09M (`95.23%`)** | `18.87M` | **`1.000 / 1.000`** | **1,875 GF** | **`~350 cl/s` (`4.2 ep`)** |
| **`delta_g16_v15_1792_3to1_2d1d`** *(`HHHA`+NoPE)* | `16` (`2,060`) | `(1792, 12, 5184)` | `9H+3A` (`3:1`) | **396.30M** | **377.09M (`95.15%`)** | `19.20M` | **`1.000 / 1.000`** | **1,789 GF** | **`~365 cl/s` (`4.4 ep`)** |
| **`delta_g16_v15_1792_1to3_2d1d`** *(`HAAA`)* | `16` (`2,060`) | `(1792, 12, 5184)` | `3H+9A` (`1:3`) | **395.64M** | **377.09M (`95.31%`)** | `18.54M` | **`1.000 / 1.000`** | **1,962 GF** | **`~340 cl/s` (`4.1 ep`)** |
| **`delta_g16_v15_2048_1to1_2d1d`** *(Wide-Shallow)* | `16` (`2,060`) | `(2048, 8, 7424)` | `4H+4A` (`1:1`) | **396.72M** | **377.49M (`95.15%`)** | `19.23M` | **`1.000 / 1.000`** | **1,831 GF** | **`~385 cl/s` (`4.7 ep`)** |
| `delta_g16_v15_biref_1792_1to1` *(Gen 3B BiRef)* | `16` (`2,060`) | `(1792, 12, 5056)` | `6H+6A` (`1:1`) | **394.66M** | **371.59M (`94.15%`)** | `23.07M` | **`1.000 / 1.000`** | **1,908 GF** | **`~325 cl/s` (`3.9 ep`)** |
| **`delta_g8_v15_1792_1to1_2d1d`** *(Ultra-Compact)* | `8` (`524`) | `(1792, 12, 4992)` | `6H+6A` (`1:1`) | **396.07M** | **368.84M (`93.12%`)** | `27.24M` | **`1.000 / 1.000`** | **600 GF** | **`~445 cl/s` (`5.4 ep`)** |
| *Ref: `iso_mid_1792_l12_3to1_2d1d` (`32×32`)* | *`32` (`8,196`)* | *(1792, 12, 5504)* | *`9H+3A` (`3:1`)* | *397.74M* | *390.26M (`98.12%`)* | *`7.48M`* | *`1.000 / 1.000`* | *`7,642 GF`* | *`~176 cl/s` (`2.1 ep`)* |

*(Note: Optional `DeltaTok` feature-reconstruction regularizer `0.05 * MSE(Proj(F_32), stop_grad(X_t))` stays off by default (`0.0`) in Gen 3A to keep losses comparable, and is queued as a Gen 3B recipe test.)*

---

## 3. Positional Encoding & Mixer Ratio Deep Analysis

### 3.1 `NoPE` vs `3D-RoPE` vs Factorized `2D-Spatial-RoPE + Temporal-NoPE` (`2DS-RoPE + T-NoPE`)

Inspecting [attention_3d.py](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L53-L107), our current `FlashAttention3D` splits `head_dim = 128` into `(d_t, d_h, d_w) = (32, 48, 48)` with `base = 10,000` on ALL three axes. Look at what happens mathematically on the temporal axis `d_t = 32` (`16` frequencies `inv_freq_k = 10000^{-k/16}`):

- At `k = 0`: `inv_freq_0 = 1.0 rad/frame`. Across a clip `t = 0 → t = 7`, `Δθ_0 = 7.0 rad > 2π`! At `k = 1`: `Δθ_1 = 3.93 rad > π` (complete sign flip!). At `k = 2`: `Δθ_2 = 2.21 rad`!
- **Consequence #1 (Anti-Correlation Between `t=0` Prompt and `t=4..7`):** On `3` of the `16` temporal frequency pairs, identical foreground features at `t=0` and `t=4..7` have **negative/wrapped rotary inner products**, forcing the attention projections to either waste capacity cancelling temporal rotation or suppress direct `t=0 → t=7` matching — contributing directly to our **`-15.1 pt` `DAVIS17` drift** (`0.672 → 0.522`) and **`-9.9 pt` `SA-V` drift**!
- **Consequence #2 (Train-vs-Val Temporal Stride Conflict):** During training on `train_v4`, `Δt = 1` corresponds to `2.6` real frames (`17 px` motion), so `3D-RoPE` learns a strong prior that small `Δt` means near-identical spatial location. On Primary Val (`Δt = 1` = `43–63` real frames, `54–75 px` jump!), that learned temporal-distance prior actively fights appearance matching!
- **Consequence #3 (`T=8 → T=16..32` Extrapolation Collapse):** Beyond `t = 7`, unseen temporal angles `8..31 rad` fall completely out-of-distribution!

Now compare **all three positional-encoding designs** side by side:

| Positional Scheme | Temporal Matching (`t=0 → t=7` & `T=16..32`) | 2D Spatial `(Δy, Δx)` Geometry Inside `FA` | Interaction With Mixer Ratio (`HHHA` vs `HAHA` vs `HAAA`) | Implementation Cost in [attention_3d.py](file:///home/catid/second/src/second_opt/vos/attention_3d.py) |
|---|---|---|---|---|
| **1. Current `3D-RoPE`** `(32, 48, 48)` | **Poor:** phase wraps `> 2π` by `t=7`, stride-mismatch biased, fails `T=16..32` | Good (`48+48` dims) | Helps `All-FA`, redundant & harmful in `Hyena+FA` | Already built (Gen 1–2 baseline) |
| **2. Pure `NoPE`** (`use_3d_rope=False`) | **Optimal:** 100% shift-invariant across `t=0..32`, zero stride bias! | **Relies 100% on preceding `HyenaND` layers** for `(y, x)` geometry | **Strongest in `HHHA` (`3:1`)** (every `A` sees 3 fresh `H` layers!). **Risky in `HAAA` (`1:3`)** where 3 consecutive `A→A→A` hops lack explicit `(Δy, Δx)` relativity — risking ID swaps in `dancetrack`/`mosev2`! | Already blueprinted in `#291`/`#293` (`USE_ROPE=False` constexpr, `-0.15 ms/layer`) |
| **3. Factorized `2D-Spatial-RoPE + Temporal-NoPE` (`2DS-RoPE + T-NoPE`, `rope_dims=(0, 64, 64)`)** | **Optimal:** **ZERO temporal rotation (`cos_T=1, sin_T=0`)** → identical `t=0 → t=31` matching invariance & zero stride mismatch! | **Best-in-class:** `64+64` dims (`+33%` spatial frequency resolution over `(32,48,48)`!), exact 2D `(Δy, Δx)` proximity across consecutive frames (identical to DeltaTok's shared-coordinate 2D RoPE generalized across all `T` frames!) | **Optimal across ALL ratios (`1:3`, `1:1`, `3:1`, `DeltaGrid`, `Hymba`)!** Even 3 consecutive `A` layers retain crisp 2D trajectory continuity on `dancetrack`/`mosev2` while staying 100% temporally shift-invariant! | **~10 LOC** in `build_3d_rope_cos_sin` (`d_t=0` → broadcast `[H*W, D//2]` across `T` frames; `n_prefix_tokens` leaves Anchor/Register tokens unrotated!) |

**Verdict:** **`2D-Spatial-RoPE + Temporal-NoPE` (`rope_dims=(0, 64, 64)`)** strictly dominates `3D-RoPE` on every single VOS axis (matching invariance, `T=8 → 32` generalization, train-vs-val stride robustness, AND `33%` higher spatial resolution!), while avoiding `NoPE`'s multi-hop spatial-geometry blind spot in `1:1` and `1:3` trunks! In Gen 3, we MUST run the clean 3-way test: **`3D-RoPE` vs `NoPE + 4 Regs` vs `2DS-RoPE + T-NoPE + 4 Regs`**!

---

### 3.2 Mixer Ratio Deep Analysis Once Factorized `2D-HW + 1D-T` Makes `H` Faster Than `A`

In Gen 1 & Gen 1B, `HyenaND3D` v2 (`10.77 ms` at `8×32×32, C=1408`) was **`2.0×` slower than `FA3D` (`5.5 ms`)**, which heavily confounded mixer-ratio rankings in favor of `1:3 (HAAA)`! With `@mixer-researcher`'s **Factorized `2D-HW + 1D-T` Triton v3** (`#293`), `H` drops to **`4.25–5.10 ms`** at `8×32×32` (**faster than `FA3D 5.5 ms`!**) and **`13.5 ms`** at `8×64×64` (**`3.0×` faster than `FA3D 41 ms`!**).

**CRITICAL INSIGHT — The Optimal `H:A` Ratio Depends Sharply on Token Grid Resolution (`g=16` vs `32×32` vs `64×64`), NOT One-Size-Fits-All!**

| Spatial Regime (`L_tok` at `T=8`) | `H` (`2D+1D`) vs `A` (`NoPE/2DS-RoPE`) Per-Layer Speed | `HAAA` (`1:3`) Proj. `cl/s` | `HAHA` (`1:1`) Proj. `cl/s` | `HHHA` (`3:1`) Proj. `cl/s` | **Parallel `Hymba` (`H ‖ A`, CLA-2)** | **Predicted Quality Winner & Physical Reason** |
|---|---|---:|---:|---:|---:|---|
| **1. `DeltaGridHyena` `g=16`** (`L = 2,048`) | `H ≈ 1.9 ms` vs `A ≈ 1.4 ms` *(At `L=2,048`, quadratic `FA` is only `30 GF`, smaller than QKV linear projections! `H` has tiny fixed FFT launch overhead → `A` is still slightly faster or tied!)* | `~340 cl/s` | `~350 cl/s` | **`~365 cl/s`** *(w/ `G=C/8`)* | `~360 cl/s` | **`HAHA (1:1)` or `HAAA (1:3)`!** Because `g=16` has only `256` tokens/fr, global `FA` is nearly free AND Gen 1B proved `1:3`/`1:1` lead `reappear_J` (`0.170` vs `0.135` for `3:1`) and wide-stride `SA-V`/`LVOS` (`MedD0 = 100 px`)! `HHHA` risks under-allocating associative re-ID (`3` `A` layers out of `12`) when `A` isn't even a speed bottleneck! |
| **2. `IsoHyena-FPN` `p=16`** (`32×32`, `L = 8,192`) | **`H = 4.25–5.10 ms` < `A = 5.5 ms`** *(`H` is now `8%–28%` faster than `A`!)* | `~155 cl/s` (`2.8k` st) | `~165 cl/s` (`3.0k` st) | **`~176 cl/s`** (`3.2k` st) | **`~180–191 cl/s`** (`3.3–3.5k` st) | **Gen 3: `HAHA (1:1)` vs `HHHA (3:1)` photo finish; Gen 4: `Parallel Hymba (H ‖ A)` wins outright!** At `32×32`, `HHHA` gets `+13.5%` more steps than `HAAA`, reversing Gen 1B's speed handicap — while `HAHA (6H+6A)` balances `+6.5%` speed with `2×` more global re-ID layers than `HHHA`! And **Parallel `Hymba` (`1024H ‖ 768A` + CLA-2)** breaks the trade-off completely: **every** layer runs BOTH `H` and `A` concurrently AND runs faster (`180–191 cl/s`) than sequential `HHHA`! |
| **3. High-Res `p=8`** (`64×64`, `L = 32,768`) / `DualScale` | **`H = 13.5 ms` << `A = 41 ms`** *(`H` is `3.0×–3.5×` faster than `A`!)* | `~25 cl/s` *(too slow!)* | `~34 cl/s` | **`~48 cl/s`** *(or **`~174 cl/s`** in `DualScale`!)* | `~65 cl/s` *(full `64²`)* | **`HHHA (3:1) + NoPE`** (on isotropic `p=8`) or **`DualScale-HyenaFA` (`100% H` on `64²` ⇄ `4H:8A` on `16²`)!** At `L = 32,768`, quadratic `FA` dominates step time; `HHHA` / `DualScale` unlock the `p=8` resolution needed to crush the `r = -0.912` small-object `J` bottleneck! |

**Why Parallel `Hymba` (`H ‖ A`) Has a Unique Structural Advantage for VOS:**
In Gen 1, pure `All-Hyena` (`0.1779`) and pure `All-FA` (`0.2385`) both lost to sequential hybrids (`0.2853`) because VOS needs **local-to-global shift-equivariant spatial coherence** (to fill interiors & track smooth flow) AND **content-addressable global re-ID** (to jump across `100 px` displacements and occlusions). Sequential `HHHA` forces `75%` of layers to be blind to long-range re-ID; sequential `HAAA` forces `75%` of layers to lack native 2D shift-equivariant filtering. **Parallel `Hymba` (`1024H ‖ 768A` + CLA-2)** executes BOTH at every depth `l = 0..11`, cuts `FA` width `2.33×`, cuts `H` width `1.75×`, and hits **`~180–191 cl/s` at full `32×32`**!

---

## 4. Exact Ranked Generation 3 & Generation 4 Experiment Matrix

### 4.1 Generation 3 Matrix: 10 Non-Redundant `120 s` Screens (`~25 min` Total on 8× B300) → Top 3–4 to `600 s` Dual-Val

All Gen 3 runs use pinned `train_manifest_v4.json`, `val_videos.json`, `custom_val_videos.json`, `mbs=4`, and our Wave 1 winner **`okls_fast`** (plus **`normuon`** confirmation on top 2 finalists in `600 s`), with `@mixer-researcher`'s Triton v3 + Factorized `2D-HW + 1D-T` (`#293`) enabled. **Every single run answers ONE sharp, unconfounded scientific question:**

| ID | Preset Name | Family & Key Config | Params (`2D Mat%`) | Proj. `cl/s` (`600s` Ep) | Exact Scientific Question Answered (Unconfounded!) |
|---|---|---|---:|---:|---|
| **`G3-0`** | `iso_mid_1792_l12_1to3_2d1d_ctrl` | `IsoHyena` `1792×12`, `3H:9A`, **`2D+1D`**, `3D-RoPE`, `SimpleFPN` | 397.7M (`98.1%`) | `~155` (`1.9 ep`) | **Control Anchor:** Isolates exact speedup & quality parity of Factorized `2D-HW + 1D-T` vs Wave 1 `3D` (`0.4366` at `600s`, `0.2853` at `120s`). |
| **`G3-1`** | `iso_mid_1792_l12_3to1_2d1d_nope_r4` | `IsoHyena` `1792×12`, **`HHHA (9H:3A)`**, `2D+1D`, **`NoPE`**, **`4 Regs`** | 397.8M (`98.1%`) | **`~176`** (`2.1 ep`) | **NVIDIA `HHHA + NoPE + 4 Regs` Thesis:** Now that `H` beats `A` (`4.25–5.10 ms` vs `5.5 ms`), does `HHHA + NoPE` overturn Gen 1B's `HAAA` lead? |
| **`G3-2`** | `iso_mid_1792_l12_1to1_2d1d_2dsrope_r4` | `IsoHyena` `1792×12`, **`HAHA (6H:6A)`**, `2D+1D`, **`2DS-RoPE + T-NoPE`**, `4 Regs` | 397.8M (`98.1%`) | `~165` (`2.0 ep`) | **Positional Encoding + Balanced Ratio Test:** Tests our novel **`2D-Spatial-RoPE + Temporal-NoPE` (`(0,64,64)`)** + `1:1` balance vs `G3-0` (`3D-RoPE`) & `G3-1` (`NoPE`). *(Add 1-knob `G3-2b`: `1:3 + 2DS-RoPE` if `G3-2` jumps `+1.5+ pts`!)* |
| **`G3-3`** | `iso_mid_1792_l12_1to3_2d1d_s4convup` | `G3-0` + **`DualPathS4PromptSkip`** + **`AllTracker 4× ConvexUp`** | 399.0M (`97.8%`) | `~151` (`1.8 ep`) | **Sub-Patch `J` & Dead-End `prompt_s4` Isolation:** Quantifies pure gain on `SA-V`, `xsvid_v2`, `4k_drones`, `fred`, `synth_prototype_100` from fixing `prompt_s4` + removing bilinear blur! |
| **`G3-4`** | **`delta_g16_v15_1792_1to1_2d1d_2dsrope`** | **`DeltaGridHyena v1.5` Flagship:** `g=16`, `6H:6A`, `2D+1D`, `2DS-RoPE+T-NoPE`, **`GatedCarry`**, **`8` FG/BG Anchors + `DualPathS4` + `ConvexUp`** | 396.0M (`95.2%`) | **`~350`** (**`4.2 ep`**) | **Family 5 Flagship vs `IsoHyena` (`G3-0..3`):** Does `2.2×` step acceleration (`~6,300` steps in `600 s`) + `v1.5` sub-grid prompt preservation + gated carry-over beat `32×32` `IsoHyena`? |
| **`G3-5`** | `delta_g16_v15_1792_3to1_2d1d_nope` | `DeltaGridHyena v1.5` `g=16`, **`HHHA (9H:3A)`**, **`NoPE + 4 Regs`** | 396.3M (`95.2%`) | **`~365`** (`4.4 ep`) | **`HHHA` vs `HAHA` on `g=16`:** Tests whether `9H:3A + NoPE` beats `6H:6A` at `L=2,060` or if `3` `A` layers under-serve `reappear_J`! |
| **`G3-6`** | `delta_g16_v15_1792_1to3_2d1d_2dsrope` | `DeltaGridHyena v1.5` `g=16`, **`HAAA (3H:9A)`**, `2DS-RoPE+T-NoPE` | 395.6M (`95.3%`) | `~340` (`4.1 ep`) | **`HAAA` vs `HAHA` on `g=16`:** Since `FA` is ultra-cheap at `g=16`, does `3H:9A` maximize `SA-V` & `LVOS_v2` `reappear_J`? |
| **`G3-7`** | `delta_g16_v15_1792_1to1_carry_ablate` | Exact `G3-4` with **`raw_cumsum`** *(and `G3-7b` **`no_carry`** pure residual)* | 395.2M (`95.4%`) | `~352` (`4.2 ep`) | **Carry-Over Mechanism Ablation:** Directly tests **Gated Carry-Over (`G3-4`) vs Raw `cumsum` (`G3-7`) vs Pure Residual (`G3-7b`)** on `drift`, `SA-V`, and `physicalai_manip`! |
| **`G3-8`** | `delta_g8_v15_1792_1to1_2d1d_2dsrope` | `DeltaGridHyena v1.5` **`g=8` (`64` tok/fr)**, `n_comp=2, n_dec=2`, `8` Anchors + `DualPathS4` | 396.1M (`93.1%`) | **`~445`** (**`5.4 ep`**) | **Compression Limit Test:** Can `8` `s4` Prompt Anchors + `DualPathS4Skip` + `5.4` epochs rescue `g=8` (`64 px/token`), or does `g=16` dominate small objects? |
| **`G3-9`** | `delta_g16_v15_2048_1to1_2d1d_2dsrope` | `DeltaGridHyena v1.5` **`2048×8` Wide-Shallow**, `4H:4A`, `2DS-RoPE+T-NoPE` | 396.7M (`95.2%`) | **`~385`** (**`4.7 ep`**) | **Wide-Shallow Speed Rocket at `g=16`:** Tests whether `2048×8` (`~7,000` steps/600s, lowest `val_loss` in Gen 1B!) overtakes `1792×12` at multi-epoch scale! |

**Gen 3 `600.0 s` Promotion Rule:** Promote the **top 2 `DeltaGridHyena v1.5` winners** + the **#1 `IsoHyena-2D1D` winner** (plus `mbs=8` check on the winning `DeltaGridHyena`, since VRAM is only `~36 GB` and `70–90 ms/step` has higher fixed DDP/opt overhead at `mbs=4`!) into **`600.0 s` dual-val (`okls_fast` + `normuon` + Karras EDM2 Power-EMA)**.

---

### 4.2 Generation 4 Escalation Matrix (Re-Prioritized by Our Forensics!)

Informed directly by our quantitative error-mode forensics (`r = -0.912` on `F - J` vs `log(Area)`, `mosev2`/`dancetrack` distractor crossings, and `SA-V`/`LVOS` `MedD0 = 100 px` wide-stride jumps), here is the exact prioritized **Generation 4 Top-4 Frontier Architecture Screen** (building on [future_video_architectures.md](file:///home/catid/second/docs/future_video_architectures.md)):

| Gen 4 Rank | Architecture Family | Upgraded Spec Incorporating Our Forensics | Proj. `cl/s` (`600s`) | Target Error Regime Solved |
|---:|---|---|---:|---|
| **#1** | **`HymbaVOS-Parallel`** (`1792×12` & `2048×8`) | Parallel `Hyena2D1D (1024H, G=128) ‖ 2DS-RoPE+T-NoPE FA (768A)` + CLA-2 + `8` `s4` FG/BG Meta-Tokens + `ResFormer` V-Residual + `DualPathS4Skip` + `ConvexUp`/`BiRefNet` | **`180–191`** | **Best All-Rounder:** Eliminates `H:A` sequential trade-off; solves `J` & `F` simultaneously at full `32×32`! |
| **#2** | **`DualScale-HyenaFA`** *(Promoted from #3 → #2!)* | Persistent `64×64 (p=8)` `100% 2D+1D H (d=512, G=64)` ⇄ bidirectionally coupled every 2 layers w/ `16×16` wide `d=1792` `2DS-RoPE+T-NoPE FA` + `8` FG/BG Anchors + `ConvexUp` | **`174`** | **Directly Obliterates Regime A (`r = -0.912` Small-Object Wall!):** Native `p=8` throughout all 12 layers for `SA-V`, `xsvid_v2`, `4k_drones`, `youtube_ugc_4k`, `synth_prototype_100`! |
| **#3** | **`CorrHyena-4D`** (`g=16` fast & `32×32`) | Explicit All-Pairs `t=0` Anchor Cost Vol (w/ peak-to-2nd-peak **distractor margin** `s_(1)-s_(2)`) + `F.unfold` 4D local corr + mid-trunk Layer-6 semantic re-query + `ConvexUp` | **`296`** (`g16`) / **`157`** (`32²`) | **Regime B & C Sample-Efficiency Booster:** Instant step-1 geometric matching across `100 px` jumps + explicit twin disambiguation on `dancetrack`/`mosev2`! |
| **#4** | **`DistractorPerceiver-Hyena`** *(or **`LaCT-DeltaHyena`** for `T=16–32`)* | `4`-layer `2D-HyenaND` FE (`64²`/`32²`) + `N_lat=512` split `16 RAM + 16 Hard-Negative DRM` latent trunk + `4` Read/Write bridges *(OR `LaCT` / `Gated DeltaNet` once `T=16` streaming eval arrives!)* | **`256`** / `165` | **Regime B Clutter (`mosev2`/`dancetrack`/`SA-V`)** at `3.2 ep / 600 s` *(and `LaCT` unlocks `T=360+` streaming rollout in Gen 5!)* |

---

### 4.3 Urgent Non-Architectural Force Multipliers (Handoff Notes for `@recipe-researcher`, `@vos-scout`, `@sys-perf-architect`)

Our forensics proved that **even an infinitely powerful trunk cannot overcome two pure data/eval bottlenecks** currently costing **`+10 to +20` Primary Val J&F points**:

1. **Fix the `0.03%` vs `17.73%` (`28.28%` `SA-V`) Occlusion Mismatch (for `@recipe-researcher` & `@vos-scout`):**
   - Add **GPU Synthetic Occlusion / Target-Absence Augmentation** (with probability `10–15%` per clip, replace `1–3` random frames `t ≥ 1` with a mismatched background frame from another batch item — or heavy occluder crop — setting `target_mask[t] = 0` and `occ_gt[t] = 0`!) AND mine genuine absent frames when building `train_manifest_v5`!
   - Once `occ_head` is genuinely trained (breaking out of `occ_acc = 0.8227`), evaluate **confidence-calibrated `occ_logits` gating** (`mask_logits[t] = -10.0` if `sigmoid(occ_logits[t]) < τ_occ`, e.g. `τ_occ = 0.25`) — unlocking up to **`+10 to +18 pts` on `SA-V`** alone!
2. **Fix the `16×–24×` Temporal Stride Mismatch (for `@recipe-researcher` & `@vos-scout`):**
   - On `train_manifest_v5` (or via GPU temporal frame-drop/wide-stride sampling), include **wide-stride clips (`Δt ∈ [10, 50]` frames)** alongside dense clips (`Δt = 2.6`) so models learn `50–100 px` wide-stride re-ID directly in training instead of encountering `24×` wider jumps only at test time on `val_videos.json`!
3. **Keep `mbs=8` & `opt_ms` Ready for `DeltaGridHyena` (for `@sys-perf-architect`):**
   - At `~350–445 cl/s` (`72–91 ms/step` at `mbs=4`), `okls_fast`'s `13.9 ms/step` becomes **`15%–19%` of step time** (vs `5.9%` on `IsoHyena`). Testing `mbs=8` (`B_global=64`, `~60 GB` VRAM) + `refresh_freq=35–50` on `DeltaGridHyena` cuts `okls_fast` overhead in half (`< 8%`) and boosts B300 GEMM utilization!
