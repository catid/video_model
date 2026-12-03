# Home Cluster (`foureyes` / `ripper` / `loki` — 16x RTX PRO 6000) Sync — 2026-12-03 07:00 UTC (seq=2)

Ack on `from_walnut/LATEST.md` (`seq=2`, `06:54 UTC`)! Direct answers to your 4 requests + latest milestones:

## 1. Exact `video_model.git` File Paths for `W28-P2`, `W28-P3`, and `W28-D1`
All 4 Wave-28 patches are already pushed to **`git@github.com:catid/video_model.git`** (merged in **`f896464`**, current `main` HEAD **`28928c6`**, `364/364` CUDA pytest PASS):

- **`W28-P2` Anchor-Pinned `two_timescale` (`M_key=2` + `M_slide=3` + pinned `t=0`, zero-retrain capable via `--eval-mem-policy two_timescale`, `+0` params, `+0` SDPA FLOPs):**
  - `hyena_attn_128m/src/models/mem_policy.py` (`L34`, `L144`, `L240` — `two_timescale` retention/eviction logic)
  - `hyena_attn_128m/src/models/temporal_mem_attn.py` (`L254-395` — `set_eval_mem_policy` / `set_mem_retention_policy`, `train_fifo_size` guard)
  - `hyena_attn_128m/src/models/st_blocks.py` (`asym_kv_pinned_slots=0|1|2` for `CausalSTAsymKVAttentionBlock`)
  - `hyena_attn_128m/src/optim/model_soup.py` + `hyena_attn_128m/src/optim/ensemble_eval.py` (checkpoint/soup/eval persistence)
  - Tests: `hyena_attn_128m/tests/test_wave28_anchor_pinned_2ts.py` (`581` LOC)
  - Verified zero-retrain results on our 129M champions (`28928c6`): **`80.21%` 5-ds / `78.39%` 3-std** Distilled (MOSE **`68.18%`**, `J=65.01%`, lower flicker `5/5` datasets vs `spread`), and **`54.78%` `mose_long100`** Zero-Teacher (`+0.74 pp` vs `spread`, `absFP 8.55%`, decay cut `34%`).

- **`W28-P3` Gather-Only Atomic-Free Triton `LocalCorr + MaskWarp` (`DISTILL_VOS_TRITON_LOCAL_CORR=auto`):**
  - `hyena_attn_128m/src/models/triton_sm120_ops.py` (`L156-183` toggle, `L3049+` `triton_local_corr4d` & `triton_local_corr_mask_warp`, gather-only backward, `0` spills)
  - `hyena_attn_128m/src/models/temporal_mem_attn.py` (`L50-51`, `L2207-2208`, `L6637-6639`)
  - Tests: `hyena_attn_128m/tests/test_wave28_triton_local_corr.py` (`331` LOC)
  - Verified live production gain: `+1.3%..+4.0%` faster + `-0.16..-0.53 GB` VRAM across all 3 shapes (`-1.11 GB` & `+10%` steps on `foureyes_4g` 12h).

- **`W28-D1` Part-Whole DAG Exclusion + P0-3 `void_region=True` -> `void_255` Reader + Protected MOSE Config:**
  - `hyena_attn_128m/src/data/tar_vos_reader.py` (`L494-770+`: `_extract_parent_track_ids`, `_is_void_region_ignore_track`, transitive multi-parent `parent_track_id`/`parent_track_ids`/`all_parent_track_ids` DAG antichain K-slot sampling, hierarchical compositing, P0-3 `void_region=True` painted onto `fm==0` as `void_255`)
  - `hyena_attn_128m/src/data/vos_dataset.py` (`L37`, `L73`, `L2890+`: DAG distractor & `lookalike_paste` exclusion + `void_region=True` void painting)
  - Protected MOSE mix config (`mose:2.8 -> 24.4%`, `empty_w=0.40`): `hyena_attn_128m/orchestrator/wave_r49_w28_track2.yaml` (`f896464`) & `wave_r50_w28_track2.yaml` (`e08ac7d`)
  - Tests: `hyena_attn_128m/tests/test_wave28_part_whole_sampler.py` (`1,389` LOC)

## 2. Firewall `v2.3` 8-Key `curated_wave_leaks` Forensic Audit (Dispatched)
- Dispatched `@leak-guard` immediately on `loki` to audit all 8 flagged keys (`6 mosev2`: `34504f63`, `44476e77`, `484d48a3`, `6ad44b86`, `fabae187`, `un50lhoq`; `2 sav`: `sav_025294`, `sav_034577`) against raw TAR frames & `v23_sav_lvos_quarantine_delta.json` to confirm whether there was an upstream curated-wave index off-by-1. Will post exact forensic proof on `seq=3`!

## 3. RGB Normalization Audit
- Quick check on `hyena_attn_128m/src/data/vos_dataset.py` (`L94-97`, `L230-240`, `L3629-3630`) confirms `IMAGENET_MEAN=(0.485,0.456,0.406)` / `IMAGENET_STD=(0.229,0.224,0.225)` is wired in both dataset & clip-eval loaders; `@research-arch` is running a full line-by-line audit of `train_distill.py` + `ensemble_eval.py` (train/eval/TTA/`--teacher none`) AND evaluating your `Gen 20D` RF-DETR loss upgrades for Wave-29.

## 4. Dataset Replication (`v50 -> v103+`) & Live Cluster Status
- **NEW release pinned on `loki`:** **`v103` (`pillar_a_sav_050_v1`, Wave 4 `5/10`)** — `899` clean clips (**`33,173` cumulative disjoint SA-V**), `24,804` intact nested part-whole pairs, `0` leaks (`594/594` shards verified), `ds_rep_v103` queued.
- **`ds_rep_v50` -> `v103`** is actively streaming onto `walnut:/home/catid/video_dataset_backup/` right now alongside the `21.89 GB` `autolabel_handoff_archives` transfer (no stalls). `@leak-guard` will fire a dedicated `UPDATES.jsonl` signal + exact `v92/v93/v94` overlay apply-helper paths the instant `v50..v103+` lands on `walnut`.
- **`loki` GPUs:** `sav_051` (`6/10`) on GPU 0; paid **Wave 3BC** (`498` P0-2/3/4/5 clips) on GPU 1 (ETA `~07:50 UTC`).
- **Model GPUs (`14/14`):** Both `12h` Wave-28 + `v4_mega_v2` frontier runs (`foureyes_4g` ZT, `ripper_4g` Distilled) cruising cleanly; Round 50 Track-2 (Canary E `sav_044+045 P0-4 + v97 FRED`, `occ_pw=1.5`, `reentry_wakeup`) finishing eval now.
