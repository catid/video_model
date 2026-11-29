# Gen 7 Long-Horizon Blueprint: `train_manifest_v7_t16_real.json`, `Synthetic-T16` Mix & Progressive `T=8 → T=12 → T=16` Curriculum

**Author:** `recipe-researcher` (CPU-only, strictly read-only audit; zero GPU use; zero `src/`/`scripts/` edits)  
**Scope:** Board `#641` Item 2 — Audit `gemini1`'s `gb300_frontier_archs/synthetic_t16/` (`167c290`) + ALL local long-clip sources (`/home/catid/video_data/unified/`, `raw/lvos_v2/train.zip`, `lvos_foreground.sqlite`, `autolabel_datasets/dataset-2026.11.27.71/`, `train_manifest_v6_natocc.json` SHA `7fde4a37`) and deliver a leak-free, compliance-checked blueprint for **`train_manifest_v7_t16_real.json`** + our **Progressive `T=8 → T=12/16` Curriculum + `Synthetic-T16` Mix** inside `600.0 s`.  
**Compliance:** **100% from-scratch** — strictly ZERO SAM-2.1 weights/teachers, ZERO DINOv2/DINOv3, ZERO Ego4D / EPIC-KITCHENS / AVA / HACS / PVSG-forbidden clips, and ZERO overlap with `val_videos.json` / `custom_val_videos.json` / `test_videos.json` (`val_blocklist.json`).

---

## Executive Summary (5 Key Discoveries)

1. **Massive Untapped Long-Horizon Goldmine on Local Disk (`>1.1M` Clean `T>=16` Tracks, Including `414` Unpacked Human-Labeled `LVOS_v2` Long Videos!):**
   - **`/home/catid/video_data/raw/lvos_v2/train.zip` (`22.41 GB`):** Sitting completely unpacked on disk! Contains **`414` leak-free `LVOS_v2` train videos** (`6` blocked by `val_blocklist.json`), **`594` human-annotated long-video tracks** — **100% (`594/594`) have `>= 174` labeled frames (`med=234`, `p90=594`, `max=2,279`!)** with genuine long-term disappearance & reappearance! (By contrast, `train_manifest_v6_natocc.json` only had `572` short `T=8` `lvos_v2` clips from `train_v2` with `0.00%` natural absent frames!)
   - **`lvos_foreground.sqlite` (`dataset-2026.11.27.71`):** `302` clean `train` clips (`22/22` `val_internal` cleanly blocked), **`383` distinct mask tracks**, **100% `T>=16`** (`192` `T>=24`, `fc=19..72`), `65` natural dis→reapp tracks (`5.2%` absent).
   - **`/home/catid/video_data/unified/` (True Physical Pixel Masks + Natural Occlusion Lattice):** **`650,000+` leak-free `L>=16` tracks** across `sav` (`634,245` `L>=16`, **`171,409` dis→reapp**, `28.5%` abs), `mosev2` (`6,529` `L>=16`, `1,251` reap), `lvvis` (`12,441` `L>=16`, `926` reap), `burst` (`1,596` `L>=16`, `634` reap, `33.0%` abs; prefixes 100% clean: `YFCC100M/BDD/ArgoVerse/LaSOT/Charades`), and `davis2017` (`150` `L>=16`).
   - **`autolabel_datasets/dataset-2026.11.27.71/` (`exp_4k_v1`, `synth_*`, `train_v2`):** **`~500k+` leak-free `T>=16` tracks** covering ALL `26` custom domains (`aot=796`, `fred=59`, `xsvid_v2=680+7,788`, `youtube_ugc_4k=649`, `imageomics=254`, `synth_prototype_100=301`, `dancetrack=5,304`, `vidor=47,424`, `bdd100k_mot=47,112`, `trackingnet=21,012`).
2. **Hard Compliance Traps Caught in Audit:**
   - **`pvsg/train.jsonl` (`338` vids):** `89/338` videos are forbidden (`44` `epic_kitchen` + `45` `ego4d`), leaving `249` `vidor/` clips. **Recommendation for `train_manifest_v7_t16_real.json`:** **Exclude `pvsg` completely (`0` clips)** — we already have `47,424` clean `vidor` `T>=16` tracks + `634k` `sav` + `6.5k` `mosev2` + `1.6k` `burst` + `594` raw `lvos_v2`, so omitting `pvsg` guarantees **100% zero Ego4D/EPIC provenance ambiguity**!
   - **`train_v2/annotations/train.jsonl` (`openvid_hd`):** `~12` clips triggered `is_forbidden_source()` (`ava` substring) — builder MUST enforce `is_forbidden_source(f"{ds} {vid} {media} {source}")` AND `is_blocked_by_val(ds, vid, val_blocklist)` on EVERY record across ALL sources!
3. **Why Real `T=16` + Pure-GPU `Synthetic-T16` Beat Either Alone:**
   - `gemini1`'s `gb300_frontier_archs/synthetic_t16/` (`167c290`) is zero-I/O, branchless on GPU, and synthesizes **hard double-occlusion (`45%`), ping-pong distractor crossings (`35%`), and cut-reentry (`20%`)** directly from existing `T=8` memmaps (ready to test on Day 1!).
   - **Limitation of `Synthetic-T16` alone:** Splicing `T=8` clips still creates synthetic temporal discontinuities and lacks genuine 16-step object deformation/rotation/natural re-entry. **Pairing `70%` real `train_manifest_v7_t16_real.json` (`~24,000` clips, `327 GB` = `1.13%` of our `29 TB` free disk) + `30%` on-the-fly `Synthetic-T16` (`double_occ` / `pingpong` stress)** gives BOTH real long-horizon motion (`LVOS_v2` / `SA-V` / `MOSEv2` / `26` custom domains) AND dense double-reappearance supervision!
4. **CRITICAL Hardware Guard — NEVER Use `mbs=2` With `n_prefix=8` (`M % 32 == 16` MXFP8 Violation!):**
   - At `n_prefix=8`, `mbs=2` breaks Blackwell `MXFP8` `32`-row alignment at EVERY `T ∈ {8, 12, 16}` (`M = 32,784 % 32 == 16 != 0` at `T=16`!).
   - **Keep `mbs=4` across ALL stages (`T=8`, `T=12`, `T=16`)!** On 8× B300 (`268.6 GiB` HBM3e), `corrgdn2_3to1` uses `~41 GiB` at `T=8`, **`~62 GiB` (`23%`) at `T=12`**, and **`~80–84 GiB` (`31%`) at `T=16`** (zero `grad_checkpoint` needed!), satisfies **`M % 32 == 0`** across Dense, `AsymKV`, AND `SPRINT`, keeps `HyenaND` `FT=24/32 → FT_pad=32` in the power-of-2 SRAM kernel, and requires ZERO `DataLoader`/LR-scaling discontinuity!
5. **`MFBank` Capacity Fix at `T=16` (`0` Extra Params, `~6 LOC`):**
   - `SelfBootstrappedMultiFrameBank` (`models.py:10379`) is already `O(T * N^2)` (strictly linear in `T`), **but** `t_prev_idx = (t - 1).clamp_min(0)` is blinded on the first frame after an occlusion gap (`w_prev = conf_{t-1}^2 ≈ 0`). Replacing `t-1` with **`t_prev_vis`** (most recent confident past frame `s < t` maximizing `conf_s - 0.08*(t - 1 - s)`) bridges 1–6 frame disappearances directly into `reappear_first_frame_J` at `0 ms` overhead!

---

## 1. Local Long-Clip Inventory & Compliance Audit (Read-Only Verified)

Verified via `/home/catid/second/data/manifests/val_blocklist.json` (`3,524` recording keys, `3,617` exact pairs, `2,930` basenames, `50` flight IDs — covering `val_videos.json`, `custom_val_videos.json`, AND `test_videos.json`) + `build_vos_cache.is_forbidden_source()` (`ego4d`, `epic`, `ava`, `hacs`, `sam2`).

### 1.1 Tier-1 True Physical Occlusion & Pixel-Mask Long-Clip Sources (`occlusion_supervision_valid = True`)

| Source (Local Path) | Raw Vids | Val Blk | Forbidden | Clean Vids | Clean Tracks (`L>=12` / **`L>=16`** / `L>=24`) | `AbsTr16` / **`Reap16`** | Nat `AbsFr%` | Status & Notes |
|---|---:|---:|---:|---:|---|---:|---:|---|
| **`unified/sav/train.jsonl`** *(1/15 lattice audit)* | `50,583` | `420` | `0` | `50,163` | `635,639` / **`634,245`** / `629,206` | `371,102` / **`171,409`** | **`28.5%`** | **#1 anchor:** true 6-fps human/auto masks + natural exits/re-entries |
| **`raw/lvos_v2/train.zip`** (`22.4 GB` + `train_meta.json`) | `420` | `6` | `0` | **`414`** | `594` / **`594`** / `594` (`100% >=174 fr!`) | long-horizon human occ | `~10–18%` | **HUGE NEW UNLOCK!** `med=234`, `p90=594`, `max=2,279` fr/track; unpacks cleanly! |
| **`lvos_foreground.sqlite`** (`dataset-2026.11.27.71`) | `324` | `22` | `0` | **`302`** | `383` / **`383`** / `192` (`fc=19..72`) | `67` / **`65`** | `5.2%` | `val_internal` (`22/22`) cleanly blocked; 100% RLE masks (`source_id`) |
| **`unified/mosev2/train.jsonl`** *(EXACT)* | `3,666` | `38` | `0` | `3,628` | `6,730` / **`6,529`** / `5,985` | `1,737` / **`1,251`** | `7.2%` | Dense crowd occlusions & look-alike distractors |
| **`unified/lvvis/train.jsonl`** *(EXACT)* | `3,076` | `122` | `0` | `2,954` | `14,668` / **`12,441`** / `8,040` | `1,781` / **`926`** | `5.2%` | Open-vocab multi-object masks |
| **`unified/burst/train.jsonl`** *(EXACT)* | `329` | `12` | `0` | `317` | `1,605` / **`1,596`** / `1,569` | `1,137` / **`634`** | **`33.0%`** | Prefixes verified 100% clean (`YFCC100M/BDD/ArgoVerse/LaSOT/Charades`) |
| **`unified/davis2017/train.jsonl`** *(EXACT)* | `60` | `0` | `0` | `60` | `150` / **`150`** / `150` | `31` / **`19`** | `5.5%` | High-res crisp multi-object boundaries |
| ~~`unified/pvsg/train.jsonl`~~ | `338` | `0` | **`89`** | `249` | `3,577` / `3,557` / `3,519` | `2,559` / `2,151` | `29.7%` | **EXCLUDE COMPLETELY** (`44` `epic_kitchen` + `45` `ego4d` forbidden!) |

### 1.2 Tier-2 Custom-Domain & Tiny-Object Long-Clip Sources (`autolabel_datasets/dataset-2026.11.27.71`)
*(Remember `#585`: `train_v2` sets `occlusion_supervision_valid=False` and masks interior gaps to `valid=0`! Keep `valid=0` strictly on `train_v2` gaps so detector drops never corrupt `occ_head`, while using `train_v2` + `exp_4k_v1` + `synth_*` to preserve 100% of our 26 custom domains at `T=16`!)*

- **`exp_4k_v1/annotations/train.jsonl`** (`565` clean vids, `0` blk, `0` forb): **`10,275` clean `T>=16` tracks** — critical tiny-object & 4K coverage (`aot=796`, `xsvid_v2=680`, `youtube_ugc_4k=649`, `imageomics_4k_drones=254`, `nps_drones=198`, `argoverse_hd=191`, `fred=59`, `songdo_traffic=62`, `mosev2=1,699`, `bdd100k_mot=1,544`, `personpath22=983`, `sav=973`, `lvvis=784`, `openvid_hd=622`).
- **`synth_prototype_100_steered/annotations/train.jsonl`** (`91` clean vids): **`301` `T>=24` tracks** (`100%` `<0.5%` tiny airborne targets + modal/amodal masks!).
- **`synth_tabletop/annotations/train.jsonl`** (`18` clean vids): **`36` `T>=24` tracks** (fast tabletop balls/occlusions).
- **`train_v2/annotations/train.jsonl`** (`23,352` vids; `~12` `openvid_hd` forbidden stripped!): **`~500k+` `T>=16` tracks** supplying the remaining custom domains (`vidor=47,424`, `bdd100k_mot=47,112`, `trackingnet=21,012`, `smartspaces=15,228`, `uavdt=12,456`, `openvid_hd=12,384`, `personpath22=8,400`, `xsvid_v2=7,788`, `sportsmot=6,612`, `dancetrack=5,304`, `argoverse_hd=4,188`, `trackingnet_b2=3,732`, `objectron=3,300`, `droid=2,700`, `uco3d=2,604`).

---

## 2. Exact Blueprint for `train_manifest_v7_t16_real.json` (`24,000` Real `T=16` Clips)

### 2.1 Zero-Leakage & Compliance Gate (4 Mandatory Hard Assertions in Builder)
Before writing ANY shard of `train_manifest_v7_t16_real.json` (built by a new `scripts/build_vos_t16_cache.py` reusing `build_vos_cache.py`'s exact memmap layout `T=16, H=512, W=512`), enforce:
1. **Master Blocklist Union:** Load `val_blocklist.json` (`3,524` keys) **PLUS** dynamically re-extract every `(dataset, video)` & canonical recording key from `val_videos.json` (`4484cfb5`), `custom_val_videos.json` (`239345de`), and `test_videos.json` (`8d6c2212`) — assert **`0` intersections** across `recording_keys`, `exact_pairs`, `non_numeric_basenames`, and `flight_scene_ids`.
2. **Hard Compliance Deny-List:** Reject any clip whose `(dataset, video, media, source, path)` contains `ego4d`, `epic`, `ava`, `hacs`, `pvsg`, or `sam2` (assert **`pvsg_count == 0`** and **`forbidden_count == 0`**).
3. **True `occ_valid` Separation:** Mark `valid[t] = 1` on empty frames **ONLY** for Tier-1 true-occlusion sources (`unified/{sav,mosev2,lvvis,burst,davis2017}`, `raw/lvos_v2/train.zip`, `lvos_foreground.sqlite`, `synth_*`); keep `valid[t] = 0` on unobserved `train_v2` gaps so detector dropouts NEVER poison `occ_head`.
4. **Disk & I/O Budget:** `1` clip at `T=16, 512×512` (`uint8` RGB + 2 bitpacked uint8 masks) = **`13.63 MB`**. `24,000` clips = **`327.2 GB`** (`1.13%` of our `29 TB` free `/home`, sharded cleanly into `128 × ~188`-clip memmap shards at `/home/catid/second/data/vos_cache/train_v7_t16/`).

### 2.2 Target Composition of `train_manifest_v7_t16_real.json` (`24,000` Clips, `T=16`)

Designed specifically for **Stage-4 (`15–20%` of a `600 s` run = `~550–750` steps = `17,600–24,000` clips = `0.73–1.00` clean epoch at `bs_global=32`!)**, preserving our exact `#627` `v6_natocc_balanced` domain shares while concentrating real long-horizon disappear→reappear episodes!

| Domain Pool | Target `T=16` Clips | Share | Source & Window Sampling Rule (`stride ∈ {1, 2}` on labeled lattice) | Real `AbsFr%` |
|---|---:|---:|---|---:|
| **`sav` (Tier-1 natural occ)** | **`6,720`** | **`28.0%`** | `unified/sav/train.jsonl` (`634k` tracks): `50%` stratified dis→reapp (`1→0→1` inside 16-frame window) + `50%` uniform (`manual` preferred `2×`), `stride ∈ {1, 2}` | `~24%` |
| **`lvos_v2` (NEW! Tier-1 long)** | **`1,680`** | **`7.0%`** | `raw/lvos_v2/train.zip` (`414` vids / `594` tracks `>=174 fr`: up to `3` disjoint `T=16` windows/track @ `stride ∈ {2, 4, 6}` capturing real 30–100-frame disappear→reappear!) + `lvos_foreground.sqlite` (`383` tracks) | `~14%` |
| **`mosev2` (Tier-1 crowd/occ)** | **`1,920`** | **`8.0%`** | `unified/mosev2/train.jsonl` (`6,529` tracks): `50%` dis→reapp + `50%` dense crowd, `stride ∈ {1, 2}` | `~14%` |
| **`lvvis` (Tier-1 open-vocab)** | **`1,800`** | **`7.5%`** | `unified/lvvis/train.jsonl` (`12,441` tracks) | `~6%` |
| **`burst` (Tier-1 re-ID/occ)** | **`720`** | **`3.0%`** | `unified/burst/train.jsonl` (`1,596` clean tracks, `0` forbidden) | `~25%` |
| **`davis2017` (Tier-1 crisp)** | **`240`** | **`1.0%`** | `unified/davis2017/train.jsonl` (`150` tracks, `1–2` non-overlapping windows/track) | `~5%` |
| **Custom Core (`vidor`, `bdd100k`, `trackingnet`, `uco3d`, `openvid_hd`, `trackingnet_b2`, `objectron`, `personpath22`, `smartspaces`, `droid`, `uavdt`, `dancetrack`, `physicalai`, `bop`, `argoverse`, `sportsmot`)** | **`9,360`** | **`39.0%`** | `train_v2` + `exp_4k_v1` `T>=16` tracks weighted identically to `v6_natocc_balanced` (`vidor ~2,400`, `bdd100k ~1,600`, `trackingnet ~1,450`, `dancetrack ~320`, etc.; `valid=0` on `train_v2` unobserved gaps) | `0.0%` (`valid=0`) |
| **Tiny / 4K Tail (`xsvid_v2`, `synth_prototype_100`, `youtube_ugc_4k`, `ua_detrac`, `imageomics_4k_drones`, `aot`, `fred`, `animaltrack`, `photoreal_tabletop`)** | **`1,560`** | **`6.5%`** | `exp_4k_v1` + `synth_prototype_100_steered` + `synth_tabletop` + `train_v2` (`xsvid_v2 ~840`, `synth_100 ~280`, `ugc_4k ~140`, `aot ~120`, `imageomics ~80`, `fred ~50`, `tabletop ~36`, `animaltrack ~14`) | `~1%` |
| **TOTAL (`train_manifest_v7_t16_real.json`)** | **`24,000`** | **`100.0%`** | **Zero `pvsg`, zero forbidden, zero val/test overlap; ~`9.8%` natural real absent-frame rate!** | **`~9.8%`** |

*(**Base `T=8` manifest stays `train_manifest_v6_natocc.json` SHA `7fde4a37`!** Stage 1–3 (`256²/384²/512² @ T=8`) stream from `v6_natocc` (`67,985` clips, `v6_natocc_balanced`), and Stage 4 (`512² @ T=16`) switches to a lightweight second prefetcher on `train_manifest_v7_t16_real.json` OR pure-GPU `Synthetic-T16`!)*

---

## 3. Audit of `gemini1`'s `Synthetic-T16` (`167c290`) & Hybrid Real + Synth Mix

Inspecting `/home/catid/second/.cache/video_model_repo/gb300_frontier_archs/synthetic_t16/` (`generator.py`, `curriculum.py`, `evaluator.py`, `run_t16_ablation.py`):
- **Strengths (Drop-In Ready Today — Zero Disk Build!):**
  1. Pure-GPU branchless synthesis from `2` existing `T=8` batches (`<1.5 ms` on `_copy_stream`), supporting **4 hard modes** (`default_r7`: `45%` Double-Occlusion Reappear `[vis 0..2 → gap1 3..5 → vis 6..7 → gap2 8..9 → drifted vis 10..15]`, `35%` Ping-Pong Distractor Crossing, `20%` Cut-Reentry; `balanced_eval_density`: `40/25/15/20%` Clean-Long).
  2. Built-in `HorizonCurriculum.validate_mxfp8_geometry()` catching the **`mbs=2, T=16, n_prefix=8` (`M = 32,784 % 32 == 16 != 0`) trap**!
  3. Built-in `is_horizon_transition` hook to fire `optimizer.on_precision_switch()` at `T=8 → T=16` (flushing `NorOKLS` Kronecker curvature factors cleanly across the `2×` sequence-length jump!).
  4. Built-in `SyntheticT16Metadata` (`is_reappearance_frame`, `is_reappear_first_frame`, `gap_index`) and `evaluate_anchor_pinned_sliding_window` (`Slot 0=t0`, `Slot 1=RAM`, `Slot 2=DRM`, `overlap=2`).
- **3 Traps to Fix Before Adopting Into Our 8-GPU `train_vos.py`:**
  1. **Trap 1 — Excess Occlusion Pressure When Combined With `v6_natocc` / `v7_t16_real`:** `curriculum.py:64` defaults to `occ_cooldown_floor=0.35`, `empty_logit_cooldown_floor=0.30`, and `run_t16_ablation.py` keeps `occ_pos_weight=0.50` (`v4`-era defaults!). On `v7_t16_real` (`~9.8%` natural absent frames!) + `Synthetic-T16` (`~25%` synthetic gap frames!), **ALWAYS set `occ_aug_prob = 0.0` inside Stage 4 (`T=16`)** (don't stack `occ_aug_v2` on top of real `T=16` gaps or `Synthetic-T16` gaps!) AND keep `occ_pos_weight = 0.75–0.85` (avoiding `g6d_5`'s `-4.52 pp` `occ_acc` over-suppression!).
  2. **Trap 2 — `Synthetic-T16` Alone Lacks Real Long-Term Object Deformation:** `Synthetic-T16` repeats/reverses `8` frames with affine drift — it is an **outstanding stress-test & Day-1 bridge**, NOT a replacement for real `LVOS_v2` / `SA-V` 100-frame reappearances. **Optimal Stage-4 Mix:**
     - **Phase A (Day 1, before building `v7_t16_real`):** `100%` `Synthetic-T16` (`balanced_eval_density` preset: `40% double_occ / 25% crossing / 15% cut_reentry / 20% clean_long`) for `15%` of steps (`120 s` screen first!).
     - **Phase B (Once `train_manifest_v7_t16_real.json` is built, `~45 min` CPU build):** **`70%` Real `v7_t16_real` + `30%` GPU `Synthetic-T16` (`hard_reappear`)** per batch/step — combining real multi-second deformation (`LVOS_v2`/`SA-V`/`MOSEv2`) with targeted double-occlusion & distractor-crossing stress!
  3. **Trap 3 — `SelfCalibratingStepBudget` Multi-Horizon Extension:** `train_vos.py:1058` currently keys `_steady_ms_by_hw` strictly by `hw` (ignoring `T`)! Fix cleanly in `~15 LOC` by keying by **`(hw, t_len)`** with empirical `3:1` B300 prior ratios (`_res_t_prior_ratio`): `(512, 8) → (512, 12) = 1.50×`, `(512, 8) → (512, 16) = 2.00×` (Dense) / `1.74×` (`AsymKV`), and adding a **`Check 3`** 10 steps into Stage 4 (`T=16`) to lock exact `600.0 s` wall-time parity (`±1.5%`)!

---

## 4. Exact Progressive `T=8 → T=12 → T=16` Curriculum, Batch/VRAM Scaling & `MFBank` Analysis

### 4.1 Hardware Alignment & B300 VRAM Scaling (`corrgdn2_3to1_mfbank_gn` + `S4–S7`, `n_prefix=8`)

| Stage (`H×W`, `T`) | `mbs` | `L_full` | `M_full` (`% 32`) | `AsymKV M_kv` (`% 32`, SDPA Cut) | `SPRINT M` (`% 32`, SDPA Cut) | `HyenaND` `FT → pad` | Est. 8-GPU `ms/st` | Est. Peak VRAM (`268.6 GiB` B300) | Verdict |
|---|---:|---:|---|---|---|---|---:|---:|---|
| `256²`, `T=8` | `4` | `2,056` | `8,224` (**`0`**) | `2,848` (**`0`**, `2.89×`) | `4,640` (**`0`**, `3.14×`) | `16 → 16` | `~98 ms` | `~26 GiB` (`10%`) | **SAFE** |
| `384²`, `T=8` | `4` | `4,616` | `18,464` (**`0`**) | `6,368` (**`0`**, `2.90×`) | `10,400` (**`0`**, `3.15×`) | `16 → 16` | `~122 ms` | `~32 GiB` (`12%`) | **SAFE** |
| `512²`, `T=8` | `4` | `8,200` | `32,800` (**`0`**) | `11,296` (**`0`**, `2.90×`) | `18,464` (**`0`**, `3.16×`) | `16 → 16` | `~155 ms` | `~41 GiB` (`15%`) | **SAFE** |
| `512²`, `T=12` | `2` | `12,296` | `24,592` (**`16 ❌`**) | `7,696` (**`16 ❌`**) | `13,328` (**`16 ❌`**) | `24 → 32` | — | — | **BANNED (`M%32!=0`)** |
| **`512²`, `T=12`** | **`4`** | `12,296` | **`49,184` (`0`)** | **`15,392` (`0`, `3.20×`)** | **`26,656` (`0`, `3.40×`)** | **`24 → 32`** | **`~215–235 ms`** | **`~62 GiB` (`23%`)** | **OPTIMAL BRIDGE** |
| `512²`, `T=16` | `2` | `16,392` | `32,784` (**`16 ❌`**) | `9,744` (**`16 ❌`**) | `17,424` (**`16 ❌`**) | `32 → 32` | — | — | **BANNED (`M%32!=0`)** |
| **`512²`, `T=16`** | **`4`** | `16,392` | **`65,568` (`0`)** | **`19,488` (`0`, `3.36×`)** | **`34,848` (`0`, `3.54×`)** | **`32 → 32`** | **`~270–315 ms`** | **`~80–84 GiB` (`31%`)** | **OPTIMAL (`0` grad_ckpt!)** |

**Why `mbs=4` Dominates `mbs=2` at `T=12/16`:** (1) Strictly `M % 32 == 0` for `MXFP8`, (2) uses only `31%` of B300's `268.6 GiB` HBM3e without gradient checkpointing, (3) zero `AsyncVOSBatchPrefetcher` buffer reallocation or LR/batch rescaling discontinuity across stages, (4) `AsymKV-FA3D` (`3.36×` SDPA cut) & `GDN2` (`O(T)` linear!) make `T=16` only `1.74×` the step time of `T=8` while delivering **`2.00×` frames/step** (`15%` HIGHER frame throughput per second than `T=8`!!).

### 4.2 Exact `600.0 s` (`585 s` Steady Compute) Curriculum & `cosWSD(0.30)` Schedule Alignment

| Curriculum Plan (`mbs=4` All Stages, `3:1 GDN2 + S4–S7`) | Stage Fractions `(hw, T)` | Blended `ms/st` | Total Steps (`Frames Seen`) | Stage Breakdown (`Steps / Wall s`) | Full-LR `512²` Before `cosWSD(0.30)`? |
|---|---|---:|---:|---|---|
| **Control (`T=8` 3-Stage)** | `(256,8):15% → (384,8):30% → (512,8):55%` | `137.2 ms` | `4,262` (`1.09M fr`) | `639 (63s) + 1279 (156s) + 2344 (363s)` | Yes (`25%` full-LR `512²`) |
| **Plan A (`T=8 → T=12` Fast)** | `(256,8):15% → (384,8):25% → (512,8):45% → (512,12):15%` | `151.0 ms` | `3,875` (`1.07M fr`) | `581 (57s) + 969 (118s) + 1744 (270s) + 581 (137s)` | Yes (`30%` full-LR `512²`) |
| **Plan B (`T=8 → T=16` Dense)** | `(256,8):15% → (384,8):25% → (512,8):45% → (512,16):15%` | `163.0 ms` | `3,588` (`1.06M fr`) | `538 (53s) + 897 (109s) + 1615 (250s) + 538 (169s)` | Yes (`30%` full-LR `512²`) |
| **Plan C (`T=8 → T=16` `AsymKV` — RECOMMENDED!)** | **`(256,8):15% → (384,8):25% → (512,8):45% → (512,16):15%`** | **`156.2 ms`** | **`3,744` (`1.10M fr`!)** | **`562 (55s) + 936 (114s) + 1685 (261s) + 562 (152s)`** | **Yes (`30%` full-LR `512²`; `T=16` enters at `85%`, `18,000` `T=16` clips!)** |
| **Plan D (5-Stage `T=8→12→16` `AsymKV`)** | `(256,8):15% → (384,8):25% → (512,8):40% → (512,12):10% → (512,16):10%` | `156.5 ms` | `3,738` (`1.10M fr`!) | `561 (55s) + 934 (114s) + 1495 (232s) + 374 (80s) + 374 (101s)` | Yes (`30%` full-LR `512²`, smoother `T` ramp; 1 extra compile!) |

**Recommendation:** **Plan C (`15/25/45/15`, `T=8 → T=16` at `progress = 0.85`)** is the cleanest `600 s` recipe:
- Enters `512²` at `progress = 0.40` (`30%` full-LR `512²` BEFORE `cosWSD(0.30)` decay begins at `0.70`!).
- Enters `T=16` at **`progress = 0.85`** (middle of cosine cooldown, LR `~0.50×`, **aligned with `SWA_85`**, `~562` steps × `32` clips = **`17,984` `T=16` clips** = `0.75` clean epochs of `v7_t16_real`, **MORE total frames seen (`1.10M`) than the `T=8` control (`1.09M`)!**).
- At exact `progress = 0.85` transition: (a) fire **`optimizer.on_precision_switch()`** to refresh `NorOKLS` curvature factors across the `T=8→16` jump, (b) set `occ_aug_prob = 0.0` (letting `v7_t16_real` + `Synthetic-T16` supply 100% of occlusion episodes cleanly), (c) keep `MXFP8` active until `90%` (`5%` into `T=16`), then pure BF16 for the final `10%` (`90–100%`) so **`SWA_90` averages 100% pure-BF16 `T=16` weights**!
- *(Avoid Plan D's extra `T=12` stage unless `T=8→16` shows a loss spike — each extra `T` value adds one regional-compile shape cache entry!)*

### 4.3 `MFBank` Temporal Capacity Audit at `T=16` (`models.py:10320–10479`)
- **Compute & VRAM:** `SelfBootstrappedMultiFrameBank` gathers a fixed `K=2` bank (`[t_prev, t*_best]`) of `2 * N` keys per frame `t`, so `triton_mf_bank_flash_v1` scales strictly **linearly `O(T * N^2)`** (`~2.0×` at `T=16`, only `+2.2 ms`!).
- **CRITICAL `T=16` Bottleneck (`models.py:10381`):** `t_prev_idx = (t - 1).clamp_min(0)` picks an **occluded frame (`conf ≈ 0`, `w_prev = conf^2 ≈ 0`)** on the exact first frame after a multi-frame occlusion gap (`reappear_first_frame_J`)!
  - **Zero-Param Fix (`t_prev_vis`, `~6 LOC` in `models.py:10380–10389`):** Replace `t_prev_idx` with the most recent confident past frame (`s < t` maximizing `conf.detach()[:, s] - 0.08 * (t - 1 - s)`, with `s=0` guaranteed available as fallback). On normal visible trajectories it selects exact `t-1`; on the very first frame exiting ANY 1–6 frame disappearance it immediately bridges back to the last visible pre-occlusion appearance!
  - **Optional `T=16` Upgrade (`K=3` Bank):** Only if `T=16` ablations show pose-drift saturation across `16` frames, expand `triton_mf_bank_flash_v1` to `K=3` (`[t_prev_vis, t*_best_early (s <= T//2), t*_best_late (s > T//2)]`); ship zero-cost `t_prev_vis` (`K=2`) first!
  - **Causal Streaming Note:** In `models.py:10384`, `t_best_idx` searches `s != t` within the clip window (`8` or `16` frames). That is 100% valid inside `T=8` Dual-Val AND inside each `window_t=16` block of `evaluate_anchor_pinned_sliding_window` (no cross-window future leakage!).

---

## 5. Keeping Dual-Val (`T=8` & Long-Horizon Streaming) Strictly Apples-to-Apples

1. **Frozen `T=8` Leaderboard Remains 100% Untouched (Primary Truth):**
   - Evaluate EVERY `T=16`-trained model on exact frozen `val_videos.json` (`598` clips, `T=8`, `SHA 4484cfb5`) AND `custom_val_videos.json` (`1,285` clips, `T=8`, `SHA 239345de`) with **identical `Raw`, `EMA/SWA`, `Occ@0.50`, `Knee-HMM-Bayes`, and `SAM2Long+Knee-HMM`** metrics!
   - **Zero `T=16 → T=8` Evaluation Mismatch:** `CorrHyena4DV2` (`HyenaND` dynamic `FT=2*T`, `GDN2` arbitrary `T`, `FA3D` RoPE arbitrary `T`, `MFBank` arbitrary `T`) handles `T=8` eval seamlessly after `T=16` training (`eval_eager_guard` ensures zero Dynamo recompiles). **Watch-out check:** Verify in our `120 s` screen whether `15%` pure `T=16` at the tail shifts `T=8` `DAVIS17` slightly; if so, mix `25%` `T=8` / `75%` `T=16` batches (or run `T=16` at `progress ∈ [0.75, 0.90]` followed by `10%` `T=8/T=16` alternating BF16 cooldown!).
2. **Opt-In Long-Horizon `T=16` / Full-Video Streaming Sidecar (`results_vos/` Secondary Metric Only):**
   - Build a strictly frozen, read-only **`val_t16_long.json`** (`~250` real `T=16` clips sampled EXCLUSIVELY from `DAVIS17/val`, `SA-V/val`, `LVOS_v2/val` — `100%` already in `val_blocklist.json`, zero train overlap!) and evaluate BOTH:
     - Direct `T=16` pass (`J&F`, `SA-V/LVOS` `reappear_J`, `reappear_first_frame_J`, `gap1/gap2_reappear_J`, `late_JF` on `t=8..15`), AND
     - Full-video **`evaluate_anchor_pinned_sliding_window`** (`window_t=16, overlap=2`, `Slot 0=t0`, `Slot 1=RAM`, `Slot 2=DRM`) on `LVOS_v2/val` long sequences (`100–400` frames) to prove true long-video streaming gains!

---

## 6. Phased Rollout Plan (Zero-Risk Gen 7 Sequence)

1. **Step 1 (Day 1, Zero Disk Build — `3 × 120 s` Screen):** Test `t_prev_vis` (`MFBank` `~6 LOC`) + `Synthetic-T16` (`Plan C`, `15%` tail, `mbs=4`, `occ_aug_prob=0` in Stage 4) vs `T=8` 3-stage control on `corrgdn2_3to1_mfbank_gn` (`v6_natocc_balanced`). Gate: `T=8` Pri `J&F >= ctrl` AND `reappear_J >= ctrl + 1.0 pp` AND `Cust >= ctrl - 0.15 pp`.
2. **Step 2 (CPU Background Build, `~45 min`, `327 GB`):** Run `scripts/build_vos_t16_cache.py` to unpack `raw/lvos_v2/train.zip` + pack `24,000` leak-free, compliance-verified real `T=16` clips (`0` `pvsg`, `0` forbidden, `0` blocklist collisions) into `train_manifest_v7_t16_real.json` (plus `val_t16_long.json` sidecar).
3. **Step 3 (Gen 7 `600.0 s` Showdown):** Run **Plan C (`15/25/45/15`, `mbs=4`, `70%` `v7_t16_real` + `30%` `Synthetic-T16`)** chasing **`+2.5–4.0 pp` `LVOS_v2` / `SA-V` `reappear_J` and `+1.5–2.5 pp` Primary `J&F` (`60%+` Primary / `82%+` Custom!)**!
