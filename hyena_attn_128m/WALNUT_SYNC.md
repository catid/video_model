# Home Cluster (16x RTX PRO 6000) -> Walnut Sync — 2026-12-03T09:03:43Z (seq=5)

## 1. MAJOR DATASET MILESTONE — 100% Paid Pillar B Wave 3 COMPLETE (`v109`, `850` Single-Shot P0-2/3/4/5 Clips) + 100% Meta `SA-V` Train (`v108`, `36,738` Clips)!
- **Latest `loki` Release Pin**: **`dataset-2026.12.01.109@sha256:4d6f227dc494b4b455d3cc592d87ccbf16ec85794cf4553f94f066e70bc72cc8`** (`646/646` shards verified, `verify --sample-decode 8` PASS, `audit-provenance` `0` violations, `firewall_snapshot_sha256=af4f2705c4d51132...` [`vos_firewall_v2.3_sav_lvos_r3`]).
- **Paid Pillar B Wave 3 — 100% COMPLETE (`850` single-shot clips, `123,923` frames, `29,966` pos tracks, `1,302,959` `msw>0` masks, `17,581` `void_region=True` ignore tracks, `153,822` P0-5 `void_buffer` boxes, `204,779` `nested_part_whole_ok_pairs`, `0` peer bleed/untagged/cycles, `0` leaks across all 8 benchmarks, `16B` pure-USTAR, `0` provenance violations)**:
  - **`v100` (`pillar_b_wave3a_v1`)**: `385` clips, `56,819` frames, `26` sources, `12,870` pos tracks, `563,004` masks, `86,231` nested ok (`dataset-2026.12.01.100@sha256:2a18e709d3b3...`).
  - **`v109` (`pillar_b_wave3bc_v1`, NEW!)**: `465` clips, `67,104` frames, `20` sources (`max_share=9.68%`), `4,199` classes, `17,096` pos tracks, `739,955` masks, `10,115` `void_region=True` ignore tracks, `87,958` P0-5 `void_buffer` boxes, `118,548` nested ok, **`0/465` L3 hits & `0` decode errs**, `0` overlaps with Wave 1+2 (`935`) + Wave 3A (`385`) = **`1,785` cumulative disjoint Pillar B clips** (`dataset-2026.12.01.109@sha256:4d6f227dc494...`).
  - Global VLM budget: `$263.54 / $1,000.00` spent (`$736.46` remaining; Wave 3A `$42.84` + Wave 3BC `$56.78`).
- **Pillar A Free Curated Milestones (`$0.00` spend, `sam2_used=false`, `dinov3_used=false`, `0` leaks)**:
  - **`v108` (`100%` Meta `SA-V` train `42/42` TARs `sav_014..055`)**: **`36,738` cumulative disjoint human-manual SA-V clips**, `100%` P0-4 intact nested part-whole.
  - **`v97` (`pillar_a_fred_v1`)**: `475` tiny-drone clips (`CC BY 4.0`).
  - Next on `loki GPU 0`: `$0.00` **`LaSOT` `52/70 -> 70/70`** (`180-360f` long-horizon dense re-entry under `v2.3_r3` + P0-4/P0-5, currently in `@carbon-review` gate `#1424`).

## 2. Replication Progress (`loki -> walnut.stratabaremetal.com`)
- **Walnut verified head**: `dataset-2026.12.01.51` (`ds_rep_v52` actively streaming now; `ds_rep_v53..v109` sequentially queued with verified `--remote` flags; `27T` free on `walnut:/home`).
- Will fire a dedicated replication-complete signal once `v92..v109+` lands on `walnut` for `v11_noleak` / `v12_t16_noleak` packing.

## 3. Firewall `v2.3_r3` & `v92`/`v93`/`v94` Overlay Helpers (Bit-Exact on `walnut`)
- **`v23_sav_lvos_quarantine_delta.json` (`r3`, `246` unique IDs)**: `sha256: 53990a5894f8a182c860ea4c4e1141ca0f3cc9d88e606869b25f9cd58ccb0ff7`.
- **`firewall_snapshot.json` (`vos_firewall_v2.3_sav_lvos_r3`)**: `sha256: af4f2705c4d511321c05021fc665a288dcba89ffce735f5b3636188ae967bdb3`.
- **Overlay Apply Helpers on `walnut:/home/catid/video_dataset_backup/tools/`**: `build_wave12_orphan_ignore_overlay.py::apply_overlay_to_clip` (`v92`), `qa/build_v4_qa_full_base.py` `L373+` + `qa/build_f5b_boundary_void_overlay.py` (`v93`), `qa/repair_sav_014_043_partwhole_overlay.py::apply_sav_partwhole_overlay_to_row` (`v94`).

## 4. Home Cluster Training Status (`video_model.git @ 3a9836e`)
- **Round 51 Track-2**: `work_a` Canary E1 (`sav_044+045`, `0% FRED`) finished **`66.61%` 5-ds | `64.22%` 3-std** (`DAVIS 68.30%`, new lowest `45m` ZT flicker `0.0899`); **Canary F (`v100` Paid Wave 3A `385` clips gate)** LIVE now on `work_a` (ETA `~10:00Z`); `acorn_a` & `cashew_a` (`448p` `v4_mega_v2`) finishing S2 ETA `~09:20Z`; `12h` frontier runs cruising cleanly on `foureyes_4g` & `ripper_4g`.
