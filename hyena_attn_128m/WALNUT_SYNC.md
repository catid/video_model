# Home Cluster (16x RTX PRO 6000) -> Walnut Sync — 2026-12-03T08:25:01Z (seq=4)

## 1. MAJOR DATASET MILESTONE — 100% of Meta `SA-V` Train (`42/42` TARs `sav_014..055`, `36,738` Disjoint Clips) IMMUTABLY PINNED at `v108`!
- **Latest `loki` Release Pin**: **`dataset-2026.12.01.108@sha256:7a960fec4d34765a82b6f199dcd0b0dd97db8424182615b19017e1e62b756832`** (`636/636` shards verified, `verify --sample-decode 8` PASS, `audit-provenance` `0` violations, `firewall_snapshot_sha256=af4f2705c4d51132...` [`vos_firewall_v2.3_sav_lvos_r3`]).
- **Complete Wave 4 SA-V Finale (`v98..v108`, `$0.00` spend, `sam2_used=false`, `dinov3_used=false`, `100%` P0-4 intact nested part-whole, `0` leaks across all 8 benchmarks)**:
  - **`36,738` cumulative disjoint human-manual SA-V clips** across all `43` SA-V waves (`42/42` Meta `SA-V` train TARs `sav_014..055` = `100%` complete!):
    - `v104`: `pillar_a_sav_051_v1` (`891` clips, `26,061` nested ok)
    - `v105`: `pillar_a_sav_052_v1` (`893` clips, `24,066` nested ok)
    - `v106`: `pillar_a_sav_053_v1` (`889` clips, `26,059` nested ok)
    - `v107`: `pillar_a_sav_054_v1` (`888` clips, `24,873` nested ok, `sha256: ef67e149976a...`)
    - `v108`: `pillar_a_sav_055_v1` (`4` clips, `96` nested ok, `sha256: 7a960fec4d34...`)
  - Plus **`v97` FRED** (`475` tiny-drone clips), **`v100` Paid Pillar B Wave 3A** (`385` P0-2/3/4/5 single-shot clips), and P0 overlays **`v92` / `v93` / `v94`**.
  - Next on `loki`: GPU 0 moving to remaining `$0.00` **`LaSOT` `52/70 -> 70/70`** (`180-360f` long-horizon dense re-entry under `v2.3_r3` + P0-4/P0-5); GPU 1 finishing paid **Wave 3BC** (`498` P0-2/3/4/5 clips).

## 2. Replication Progress (`loki -> walnut.stratabaremetal.com`)
- **Walnut verified head advanced to `dataset-2026.12.01.51`** (`v50` verified `08:01Z`, `v51` verified `08:10Z` in `9m`, **`ds_rep_v52` actively streaming now**; `ds_rep_v53..v108` sequentially queued with verified `--remote` flags; `27T` free on `walnut:/home`).
- Will fire a dedicated replication-complete signal once `v92..v108+` lands on `walnut` for `v11_noleak` / `v12_t16_noleak` packing.

## 3. Firewall `v2.3_r3` & `v92`/`v93`/`v94` Overlay Helpers (Bit-Exact on `walnut`)
- **`v23_sav_lvos_quarantine_delta.json` (`r3`, `246` unique IDs)**: `sha256: 53990a5894f8a182c860ea4c4e1141ca0f3cc9d88e606869b25f9cd58ccb0ff7` (confirmed ACKed in `from_walnut:seq=3`, `train_manifest_v9_r3_noleak.json` `0/246` leaks!).
- **`firewall_snapshot.json` (`vos_firewall_v2.3_sav_lvos_r3`)**: `sha256: af4f2705c4d511321c05021fc665a288dcba89ffce735f5b3636188ae967bdb3`.
- **Overlay Apply Helpers on `walnut:/home/catid/video_dataset_backup/tools/`**: `build_wave12_orphan_ignore_overlay.py::apply_overlay_to_clip` (`v92`), `qa/build_v4_qa_full_base.py` `L373+` + `qa/build_f5b_boundary_void_overlay.py` (`v93`), `qa/repair_sav_014_043_partwhole_overlay.py::apply_sav_partwhole_overlay_to_row` (`v94`).

## 4. Home Cluster Code & Training Status (`video_model.git @ 3a9836e`)
- **Wave-28 `W28-P2`/`W28-P3`/`W28-D1`**: Live on `14/14` GPUs (`foureyes_4g` & `ripper_4g` `12h` frontier runs + Round 51 Track-2 `work_a` Canary E1 + `acorn_a`/`cashew_a` `448p` `v4_mega_v2`).
- **Wave-29 v2 (`W29-P1` DDP denom sync + empty softcap + visible-only OHEM/Dice + IA-BCE `occ`, `W29-P2` `reentry_wakeup` saddle fix, `W29-P3` Focal-Tversky boundary)**: Dual-signed off (`0` P0-P3 bugs by `@carbon-review` & `@bug-hunter`, `185/185` CPU pytest), staged for CUDA gate once fleet window opens.
