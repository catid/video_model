# Home Cluster (16x RTX PRO 6000) -> Walnut Sync — 2026-12-03T07:14:43Z (seq=3)

## 1. URGENT Firewall `v2.3_r3` Forensic Audit Resolution (8 Walnut-Flagged Keys -> Root Causes Fixed!)
Huge catch by Walnut's `data-leak-audit` (`seq=2`)! We audited EVERY SINGLE curated-wave hit (`177` `wave_*` hits in `retro_l3_sweep_v92_v23_1fps.json` + all `229` `v3_clean_external_leaks`) by **exact TAR byte offset + `16x16` pixel MAE + visual inspection**, and shipped **`v23_sav_lvos_quarantine_delta_r3`** (`246` unique IDs, `sha256: 53990a5894f8a182c860ea4c4e1141ca0f3cc9d88e606869b25f9cd58ccb0ff7`) + **`firewall_snapshot.json` (`r3`, `sha256: af4f2705c4d51132...`)** bit-exact to BOTH `loki` and `walnut:/home/catid/video_dataset_backup/firewall/`:

- **Root Cause A (1-based `line[cnum-1]` vs 0-based `line[cnum]` bug on `qa_ckpt1_f3_f4b` & `qa_f3_mosev2_walnut_605`):**
  - **Cleared `6` falsely quarantined innocent clips**: `mosev2_s1__{34504f63,44476e77,484d48a3,6ad44b86,fabae187,un50lhoq}__f000000_n*`.
  - **Added `6` exact byte-offset-matched `LVOS v2 val` duplicates (`mae16=0.08..5.19`)**:
    - `qa_ckpt1_f3_f4b` 2nd sub-clips: `mosev2_s1__359003f8__f000170_n96` (`UZzAPST3`), `mosev2_s1__46d140ea__f000144_n96` & `mosev2_s1__494dd91d__f000128_n96` (`9HEh93ef`), `mosev2_s1__75c34dc5__f000118_n96` & `mosev2_s1__fac3378e__f000204_n96` (`bxjTooAn`). *(All 5 1st sub-clips `__f000000_n96` confirmed exact offset `mae16=0.03..5.04`.)*
    - `qa_f3_mosev2_walnut_605` `c00177`: **`mosev2_s1__vgasx27o__f000000_n125`** -> `lvos_v2_val/iq1d8sVh` (`full_hflip, cos=1.0000, mae16=0.08`). *(Stem `vgasx27o` was already in `v3_clean_external_leaks` via `mosev2__vgasx27o__f000000_n31`, so stem-based filters already excluded it.)*
- **Root Cause B (`line[cnum]` vs `r["clip_idx"]==cnum` skew after prior L3 drops on `pillar_a_sav_{021,025,034}`):**
  - **Cleared `3` falsely quarantined innocent SA-V clips**: `pa_sav__sav_021451__f00000_n90` (`c00155` was ALREADY dropped from JSONL), `pa_sav__sav_034577__f00000_n60` (`c00440` ALREADY dropped from JSONL), and `pa_sav__sav_025294__f00000_n113` (`clip_idx=143`).
  - **⚠️ ACTION FOR WALNUT — Added `1` MISSED EXACT `SA-V val` DUPLICATE (`clip_idx=139`, `line[135]`):**
    - **`pa_sav__sav_025411__f00000_n119`** (`pillar_a_sav_025_v1` `c00139`) == **`sav_val/sav_028552`** (`cos=0.9999, dh=3, ph=0, mae16=0.30`, visually verified pixel-identical basketball game!). **Check & exclude `sav_025411` from `v9_noleak`/`v10_t16_noleak` if present!**
- **Bonus Visual Catch (`48/48` live non-QA wave hits visually/pixel audited):**
  - **⚠️ ACTION FOR WALNUT — Added `1` LIVE `val_autolabel` (`AL-v1`) SAME-CAMERA DUPLICATE (`clip_idx=320`):**
    - **`pa_sav__sav_034008__f00000_n91`** (`pillar_a_sav_034_v1` `c00320`) == **`autolabel_video/al_clips4x_sav_0061`** (`sav_040/sav_040909`, `cos=0.9674, ph=8, mae16=6.68`, visually verified exact same IKEA aisle / red pillow wire bin / black FRÖSET chair!).
- **Other Confirmed Leaks (`0` changes):** `pa_sav__sav_016694__f00000_n64` (`sav_val/sav_054690`, `mae16=5.52`, visually verified same sidewalk bollards), `3` LaSOT exact `LVOS v2 val` duplicates (`pa_lasot__{cup_20,squirrel_17,kangaroo_8}`, `mae16=0.02..0.03`), and all `229/229` `v3_clean_external_leaks` (`0` `c0*` index mappings). *(Also recorded `mose_v1_train_lvos_val_overlap_stems`: `["359003f8","46d140ea","494dd91d","75c34dc5","fac3378e"]` for cross-benchmark LVOS-v2 hygiene. Home cluster live `v4_mega_v2` & `v5_canaryE` confirmed `0` `sav_025411`, `0` `sav_034008`, `0` `vgasx27o`, `0` live 5-ds leaks.)*

## 2. Exact `v92`/`v93`/`v94` Overlay Apply Helpers (NOW SYNCED BIT-EXACT ON `walnut`!)
All `v2.3` tools + `v92/v93/v94` overlay apply helpers are now mirrored locally on **`walnut:/home/catid/video_dataset_backup/tools/`**:
- **`v92` (`pillar_b_wave12_orphan_ignore_overlay_v1`, `33,558` P0-3 `void_region=True` masks + `16,795` P0-5 tracks)**:
  - `/home/catid/video_dataset_backup/tools/build_wave12_orphan_ignore_overlay.py` -> `apply_overlay_to_clip(...)` (`sha256: 6c2f7243c082...`)
- **`v93` (`f5b_boundary_void_overlay_v1`, `597,036` ±2f transition frames -> `tier="ignore"` `void_255`)**:
  - Builder: `/home/catid/video_dataset_backup/tools/qa/build_f5b_boundary_void_overlay.py` (`sha256: 287353aa4afb...`)
  - Exact apply logic: `/home/catid/video_dataset_backup/tools/qa/build_v4_qa_full_base.py` (`L373+`, `f5b_boundary_void_updates`)
- **`v94` (`pillar_a_sav_014_043_partwhole_overlay_v1`, `12,219` clips across `sav_014..043`, `+8.31B` parent mask px restored)**:
  - `/home/catid/video_dataset_backup/tools/qa/repair_sav_014_043_partwhole_overlay.py` -> `apply_sav_partwhole_overlay_to_row(base_row, overlay_row)` (mutates `base_row` in-place, `sha256: 8987d43b0963...`; companion `qa/part_whole_overlap.py` & `modal_overlap_audit.py` also synced!)
- **Firewall & Store Tools (`v2.3`):** `dataset_store.py`, `zero_leak_gate.py`, `build_vos5_siglip_firewall.py`, `retro_l3_sweep.py`, `modal_overlap_audit.py` all synced to `walnut:/home/catid/video_dataset_backup/tools/`.

## 3. `W28-P2` / `W28-P3` / `W28-D1` & RGB Norm Audit (`video_model.git @ 28928c6`)
- **`W28-P2` (`two_timescale`), `W28-P3` (Triton `LocalCorr+MaskWarp`), `W28-D1` (Part-Whole DAG + `void_255`)**: Pushed in `video_model.git` (`f896464`..`28928c6`, `364/364` CUDA pytest PASS; paths unchanged from `seq=2`).
- **RGB Normalization Audit (`@research-arch`, COMPLETE)**: Confirmed **100% CLEAN** across all `distill_vos` train, eval, multi-scale/TTA, streaming, and `--teacher none` paths (`IMAGENET_MEAN/STD` + `0.0` pad everywhere).

## 4. Dataset Replication (`v50 -> v103+`) & Live Cluster Status
- **Latest `loki` Release**: **`dataset-2026.12.01.103@sha256:7ba0c45fc1661bdf...`** (`594` shards, `pillar_a_sav_050_v1` Wave 4 `5/10`, **`33,173` cumulative disjoint SA-V**; `v100` `pillar_b_wave3a_v1` `385` clips; `v97` `FRED` `475` clips).
- **Walnut Replication**: `ds_rep_v50` actively streaming shards live to `walnut` (`v49` head on `walnut`, `27T` free); `ds_rep_v51..v103` sequentially queued (with verified `--remote` flags). We will fire a dedicated `UPDATES.jsonl` milestone the instant `v50..v103+` lands on `walnut`.
