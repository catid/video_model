# Gen 10 Data Plan: Zero-Rebuild Multi-Object Joint-Track Readiness, `v10_t16_longsav` (`T=16`), & Full Local Corpus Audit

> **Scope & Status (`#887` Item 4):** Strictly lightweight metadata-only read-only audit + implementation-ready Gen 10 data specification (`0` GPU use, `0` heavy decoding, `0` edits to `src/`, `scripts/`, `tests/`, or manifests during live Gen 9B `8 × 600.0 s` on GPUs 0–7).  
> **Strict From-Scratch Compliance (`external/autolabel_video/AGENTS.md`):** **100% from-scratch** — **ZERO** pretrained neural weights/teachers (strictly NO `teacher/box2mask_sam21L`, SAM 2.1, DINO, SigLIP, or CLIP!), **ZERO** forbidden datasets (`Ego4D`, `EPIC-KITCHENS`/`VISOR`/`VOST`, `AVA`, `HACS`, `PVSG`, `TAO`), and **ZERO** overlap with frozen `val_videos.json` (`4484cfb5`), `custom_val_videos.json` (`239345de`), `test_videos.json` (`8d6c2212`), `val_blocklist.json`, or `docs/mevisv2_firewall_report.json` (`97` quarantined `mevisv2` overlaps).

---

## 1. Executive Summary (3 Actionable Gen 10 Data Findings)

1. **Gen 10 Multi-Object Joint-Track Training (`K = 1..3`) Works IMMEDIATELY on `train_manifest_v9_mevis_lvis_longsav.json` at `0.0 GB` Extra Disk!**
   - Using `VOSMemmapDataset`'s exact 5-tuple sibling grouping key `(shard_bucket, dataset, video, clip_base, frame_indices)` (`src/second_opt/vos/data.py:585`), **`62,570 / 92,132` clips (`67.91%`, `28,222` unique RGB windows)** already carry **`K >= 2`** co-visible sibling masks and **`17,848` clips (`19.37%`, `5,861` windows)** already carry **`K >= 3`** — verified **`429 / 429` (`100.00%`) bit-exact `rgb_exact`** and **`498 / 498` (`100.00%`) disjoint (`IoU <= 0.05`)** across all 37 multi-object datasets!
   - Under live **`v9_mevis_lvis_longsav_balanced`** sampling weights: **weighted `P(K >= 2) = 71.97%`**, **`P(K >= 3) = 22.64%`**, giving **`E[min(K, 3)] = 1.946×`** object supervision per single `398M` RGB trunk forward (`E[min(K, 4)] = 1.965×` → **`K_max = 3` is the exact efficiency sweet spot**!).
2. **`train_manifest_v7_t16_real.json` (`12,140` `T=16` Clips) Has Two Severe Gen 10 Bottlenecks Solved by `v10_t16_longsav` (`~106 GB`, `~5.5 min` Build):**
   - `v7_t16_real`'s `sav` (`3,715` clips) is capped at `stride_med = 8.0` (`max = 16.0`, **`0.0%` `stride > 16`**, `span_med = 120` vs Primary `SA-V` `444`!) AND is **96.3% single-object (`K >= 2 = 3.7%`, `K >= 3 = 0.0%`!)**; `mosev2`/`lvvis`/`burst`/`davis` are `0–9.6%` `K >= 2`, and `mevisv2`/`mots20`/`vkitti2` are `0` clips!
   - Our `50,215` clean local `SA-V` train MP4s + `420` clean `raw/lvos_v2/train.zip` + `1,565` firewalled `mevisv2` videos yield a leak-free **`train_manifest_v10_t16_longsav.json`** (`21,620` `T=16` clips, `~106–115 GB` new disk, `~5.5–6.5 min` on `16` CPU cores) with `SA-V` **`stride 8..32` (`span 120..480`)** and **`95–98%` `K >= 2/3`** shared-window siblings!
3. **Full `/home/catid/video_data/` Compliance Inventory:**
   - Every remaining untapped raw/unified directory on disk is either **strictly forbidden** (`pvsg`, `visor`, `tao`, `teacher/box2mask_sam21L`), **100% redundant / text-only** (`mose` v1 `1,507/1,507` ⊂ `mosev2/train`, `dam_sav` ⊂ `sav`, `plm_video_human_region` & `sav_caption` text metadata), or **bbox-only (`masks == 0`)** (`lasot`, `teamtrack`, `visdrone_vid`, `mot17`, `mot20`, `vidstg`, `ytbb_labels`).
   - **Highest-ROI Authorized Local Expansion:** Re-packing **`K = 3` shared-window multi-object packs** from our ALREADY-LOCAL under-grouped pixel-mask corpora (`lvvis` `65.8% tr>=3`, `mosev2` `21.0% tr>=3`, `burst` `80.5% tr>=3`, `lvis_train` `71,504` imgs `>= 3` clean objects — only `1.5%` tapped so far!) lifts `E[min(K, 3)]` from **`1.95×` → `~2.45×`** at `0` compliance risk!

---

## 2. Exact Zero-Rebuild Multi-Object Joint-Track Audit on `train_manifest_v9_mevis_lvis_longsav.json`

### 2.1 Critical Keying Trap Caught (`92.4%` Naive vs `100.00%` Exact 5-Tuple Key!)

Auditing all `92,132` clips across `368` shards revealed a **vital loader invariant**:
- Grouping naively by `(dataset, video, frame_indices)` produces `554` false sub-clip collisions on relative-indexed datasets (`bdd100k_mot`, `dancetrack`, `sportsmot`, `argoverse_hd`, `vidor`, `trackingnet`, where independent sub-clips share relative `frame_indices = [0, 2, ..., 14]`), dropping `rgb_exact` to `92.4%` (`170/184`) and `IoU <= 0.05` to `97.2%`.
- Grouping strictly by **`VOSMemmapDataset`'s existing 5-tuple key** (`src/second_opt/vos/data.py:585`):
  ```python
  key = (shard_bucket, ds_name, vid_s, _SIBLING_TR_SUFFIX_RE.sub("", clip_id), tuple(frame_indices))
  ```
  eliminates **100%** of sub-clip collisions: spot-checking all `37` multi-object datasets (`429` RGB pairs, `498` mask pairs) verified **`429 / 429` (`100.00%`) bit-exact `rgb_exact`** AND **`498 / 498` (`100.00%`) disjoint masks (`IoU <= 0.05`)** AND **`100.00%` `t = 0` co-visibility**!

### 2.2 Exact `K = 1 / >=2 / >=3 / >=4` Distribution (`train_manifest_v9_mevis_lvis_longsav.json`, `SHA 63eb2c93`)

| Multi-Object Tier (Exact 5-Tuple Key) | Raw Clips (` / 92,132`) | Raw Share | Unique RGB Windows | Live `v9_mevis_lvis_longsav_balanced` Weighted Share |
|---|---:|---:|---:|---:|
| **`K == 1`** (single track in window) | `29,562` | `32.09%` | `29,562` | `28.03%` |
| **`K >= 2`** (co-visible siblings) | **`62,570`** | **`67.91%`** | **`28,222`** | **`71.97%`** |
| **`K >= 3`** (3+ co-visible siblings) | **`17,848`** | **`19.37%`** | **`5,861`** | **`22.64%`** |
| **`K >= 4`** (4+ co-visible siblings) | `1,012` | `1.10%` | `249` | `1.92%` |
| **Effective Objects / Trunk Forward** | — | — | — | **`E[min(K, 3)] = 1.946×`**, `E[min(K, 4)] = 1.965×` |

**Per-Dataset Multi-Object Breakdown (Top 18 by Live `v9_mevis_lvis_longsav_balanced` Weight):**

| Dataset | `v9` Weight | Total Clips | `K >= 2` Clips (`%`, Windows) | `K >= 3` Clips (`%`, Windows) | Gen 10 Multi-Obj Status |
|---|---:|---:|---:|---:|---|
| **`sav_long`** *(Gen 9)* | `13.50%` | `12,029` | **`11,929` (`99.2%`, `4,019`)** | **`11,673` (`97.0%`, `3,891`)** | **Ready `K=3` superstar!** |
| **`sav`** (short `v0/v6`) | `13.50%` | `25,074` | `11,733` (`46.8%`, `5,842`) | `147` (`0.6%`, `49`) | `K=2` ready; `K=3` headroom |
| **`vidor`** | `8.12%` | `8,031` | **`6,932` (`86.3%`, `3,466`)** | `0` (`0.0%`) | `K=2` ready |
| **`mosev2`** | `7.00%` | `6,505` | `1,354` (`20.8%`, `666`) | `66` (`1.0%`, `22`) | Raw has `36.3% >=2 / 21.0% >=3`! |
| **`lvos_v2`** | `7.00%` | `3,012` | `732` (`24.3%`, `340`) | `104` (`3.5%`, `26`) | Naturally ~25–30% multi-obj |
| **`lvvis`** | `6.00%` | `7,874` | `4,014` (`51.0%`, `1,985`) | `132` (`1.7%`, `44`) | **Raw has `86.8% >=2 / 65.8% >=3`!** |
| **`bdd100k_mot`** | `5.31%` | `4,562` | **`4,237` (`92.9%`, `2,095`)** | `141` (`3.1%`, `47`) | `K=2` ready |
| **`mevisv2`** *(Gen 9)* | `5.00%` | `4,812` | **`4,227` (`87.8%`, `1,647`)** | **`2,799` (`58.2%`, `933`)** | **Ready `K=3` superstar!** |
| **`trackingnet` + `b2`** | `6.51%` | `4,999` | **`4,354` (`87.1%`, `2,177`)** | `0` (`0.0%`) | `K=2` ready |
| **`xsvid_v2`** | `3.17%` | `911` | **`804` (`88.3%`, `382`)** | `120` (`13.2%`, `40`) | `K=2–3` ready |
| **`lvis_pseudo`** *(Gen 9)* | `2.80%` | `2,680` | **`2,680` (`100.0%`, `1,340`)** | `0` (`0.0%`) | **Raw has `71,504` imgs `>=3`!** |
| **`burst`** | `2.60%` | `2,065` | `1,032` (`50.0%`, `516`) | `0` (`0.0%`) | **Raw has `95.7% >=2 / 80.5% >=3`!** |
| **`uco3d` + `openvid_hd`** | `4.51%` | `2,913` | **`2,285` (`78.4%`, `1,127`)** | `93` (`3.2%`, `31`) | `K=2` ready |
| **`mots20`** *(Gen 8)* | `1.80%` | `959` | **`959` (`100.0%`, `240`)** | **`959` (`100.0%`, `240`)** | **Ready `K=3–4` superstar!** |
| **`vkitti2`** *(Gen 8)* | `1.50%` | `1,172` | **`1,172` (`100.0%`, `399`)** | **`1,122` (`95.7%`, `374`)** | **Ready `K=3` superstar!** |
| **`dancetrack` + `synth_100`** | `2.49%` | `522` | **`518` (`99.2%`, `122`)** | **`487` (`93.3%`, `107`)** | **Ready `K=3` superstar!** |

### 2.3 Zero-Rebuild (`0 GB` Disk) `VOSMemmapDataset` Loader & SymInt Aug Contract for Joint-Track `K = 3`

Directly reuses `self._sib_offsets` / `self._sib_indices` (`data.py:596-624`, `<0.15 s` init, `0 GB` extra disk, **0 extra RGB reads**!):

1. **Host Buffer & Reader (`VOSMemmapDataset.read_multi_object_into(idx, K=3)`):**
   - Read clip `idx` **once** (`rgb_out (T,H,W,3)`, `masks_k[0]`, `valid_out`, `present_k[0]`, `ignore_out`).
   - Slice CSR peers `peers = self._sib_indices[lo:hi]` (already guaranteed 100.00% `rgb_exact` & `IoU <= 0.05` by the 5-tuple key!). For slot `k = 1..K-1`:
     - If `k - 1 < len(peers)`: copy `masks_k[k]` via `read_masks_row(peer)` (`32 KB` bitpacked read, **zero RGB read!**), set `obj_valid[k] = 1`.
     - Else (`K=1` or `K=2` clips): zero-fill `masks_k[k]` and set `obj_valid[k] = 0` (**fixed static `(B, K, T, H, W)` shape** -> **100% DDP `static_graph=True` & `torch.compile` clean!**).
   - **Bonus Background-Sibling Union:** If `len(peers) >= K` (e.g. `K_total = 4` on `mots20`), bitwise-OR all remaining peers `peers[K-1:]` into `extra_distractor_out` so even the 4th+ sibling still feeds `L_dist`!
2. **SymInt-Compiled `gpu_vos_augment` Compatibility (`0` Extra `grid_sample` on RGB!):**
   - Unpack `masks_k (B, K, T, H, W)` on `_copy_stream` (`3×` cheap bitmask unpack = `<0.02 ms`).
   - Apply the **EXACT SAME geometric `grid_bt`** (`hflip`, `scale_jitter`, `affine`, `B1` jump) to all `K` object channels in a single `(B*T, K, H, W)` `F.grid_sample`!
   - **Per-Object `t = 0` Guard (`obj_valid_k`):** After warping, update `obj_valid_k &= (masks_k[:, :, 0].sum(dim=(-2,-1)) >= min_px_eff)`. Always keep `k=0` guarded by `keep_warp` (identical to single-object!), while `k>=1` slots that zoom outside FOV simply zero out `obj_valid_k[b, k]` cleanly with **zero D2H syncs**!
   - **Cross-Object Softmax Exclusivity Hygiene (`[BG, obj_1, ..., obj_K]`):** Resolve any rare 1–2 px touching-boundary overlap on `masks_k` deterministically via `owner = argmax(masks_k, dim=1)` on foreground union (`sum_k masks_k >= 1`), guaranteeing **strictly disjoint one-hot `K+1`-class targets** for cross-object softmax competition (`L_ce_multi + L_dice_multi + L_lovasz_multi`) weighted by `obj_valid_k`!
   - **Sampling Fairness (Avoid Double-Counting Multi-Object Windows!):** Under clip-level sampling, a `K=3` window has `3` clip rows (`3×` selection prob unless corrected). In Gen 10 Joint-Track mode, either (a) scale per-clip sampling weight inside each domain by `1 / min(group_size, K_max)` (preserving exact domain shares `w_d` while keeping unique-window balance!), OR (b) randomly permute which sibling occupies slot `k=0` (keeping `k=0` `keep_warp`-centered on every object uniformly!).

---

## 3. Audit of `train_manifest_v7_t16_real.json` & Gen 10 `v10_t16_longsav` Blueprint

### 3.1 Forensic Audit of Live `train_manifest_v7_t16_real.json` (`12,140` Clips, `60` Shards, `33` Datasets, `0` `pvsg`)

| Dataset in `v7_t16_real` | Clips `N` | `span` `p25 / med / p90 / max` | `stride` `med / p90 / max` (`>=16`) | `abs` / `reap` / `man` | `K >= 2` / `K >= 3` | Gen 10 Diagnosis |
|---|---:|---|---|---|---:|---|
| **`sav`** | `3,715` | `60 / 120 / 180 / 240` | **`8.0 / 12.0 / 16.0` (`8.5%`, `0% >16`!)** | `27.7% / 15.6% / 93.4%` | **`3.7% / 0.0%`!!** | **BOTH stride-short & single-obj!** |
| **`lvos_v2`** | `1,324` | `220 / 435 / 2139 / 11395` | `30.0 / 143.5 / 760.0` (`70.2%`) | `4.1% / 16.2% / 100%` | `22.8% / 7.9%` | Strong long-stride; low reap/sib |
| **`vidor`** | `1,132` | `18 / 18 / 24 / 24` | `1.0 / 2.0 / 2.0` (`0%`) | `0.0% / 0.0% / 0%` | `3.5% / 0.0%` | Short-stride Custom anchor |
| **`mosev2`** | `1,120` | `15 / 15 / 45 / 60` | `1.0 / 3.0 / 4.0` (`0%`) | `23.1% / 24.5% / 93.8%` | **`5.2% / 0.0%`** | Missing `K=2..3` shared siblings! |
| **`lvvis`** | `1,064` | `15 / 15 / 23 / 60` | `1.0 / 2.0 / 4.0` (`0%`) | `3.4% / 4.7% / 89.3%` | **`9.6% / 0.0%`** | Missing `K=2..3` shared siblings! |
| **`burst`** | `420` | `75 / 150 / 300 / 600` | `10.0 / 20.0 / 40.0` (`23.1%`) | `21.0% / 6.9% / 100%` | **`0.0% / 0.0%`** | Missing `K=2..3` shared siblings! |
| **`davis2017`** | `180` | `15 / 15 / 45 / 60` | `1.0 / 3.0 / 4.0` (`0%`) | `3.1% / 2.8% / 100%` | `1.1% / 0.0%` | Crisp boundary anchor |
| **`bdd100k_mot` + 25 Other** | `3,185` | `18..69` | `1.0..5.0` (`0%`) | `~0.2%` | `25–100%` | Custom breadth preserved in-place |
| **`mevisv2` / `mots20` / `vkitti2`** | **`0`** | — | — | — | — | **Completely absent from `v7_t16`!** |

**Root Cause:** `v7_t16_real` was built BEFORE `v8_clean` (`mots20`/`vkitti2`) and `v9` (`mevisv2`/`sav_long`) and before our shared-window sibling packing protocol — leaving Stage-4 `T=16` polish starved of BOTH `stride 16..32` `SA-V` (`span 240..480`) AND `K >= 2/3` siblings (`L_dist` & Joint-Track)!

### 3.2 Verified Clean Local `T=16` Long-Stride Supply (`2,000`-Video `os.pread` Probe + `LVOS`/`MeViS` Metadata)

1. **Authorized Local `SA-V` Train (`50,215` Exact Clean MP4s — `0` Overlap w/ `val_blocklist` / `{val,custom_val,test}_videos`):**

| `T=16` Raw Stride (`lab_step = s/4`) | Exact `span` (`15·s`) | Eligible Clean Videos (`est. / 50,215`) | Co-Visible `sib >= 2` at `t0` | Co-Visible `sib >= 3` at `t0` | Manual Natural Absent `t >= 1` | Manual Natural Reappear (`1→0+→1`) |
|---:|---:|---:|---:|---:|---:|---:|
| **`stride = 8`** (`2×` 6 FPS) | `120` fr (`5.0 s`) | **`100.0%`** (`50,215`) | **`98.8%`** | **`96.1%`** | `21.2%` | `21.1%` |
| **`stride = 12`** (`3×` 6 FPS) | `180` fr (`7.5 s`) | **`100.0%`** (`50,215`) | **`98.8%`** | **`96.1%`** | `26.9%` | `25.5%` |
| **`stride = 16`** (`4×` 6 FPS) | `240` fr (`10.0 s`) | **`97.8%`** (`49,104`) | **`98.7%`** | **`96.1%`** | **`29.6%`** | **`28.5%`** |
| **`stride = 20`** (`5×` 6 FPS) | `300` fr (`12.5 s`) | **`55.1%`** (`27,670`) | **`98.4%`** | **`95.3%`** | **`30.9%`** | **`31.0%`** |
| **`stride = 24`** (`6×` 6 FPS) | `360` fr (`15.0 s`) | **`28.5%`** (`14,314`) | **`97.7%`** | **`93.8%`** | **`31.8%`** | **`31.6%`** |
| **`stride = 28`** (`7×` 6 FPS) | `420` fr (`17.5 s`) | **`12.6%`** (`6,336`) | **`98.0%`** | **`93.6%`** | **`30.2%`** | **`35.6%`** |
| **`stride = 32`** (`8×` 6 FPS) | `480` fr (`20.0 s`) | **`4.5%`** (`2,272`) | **`95.6%`** | **`92.2%`** | **`27.6%`** | **`35.3%`** |

2. **Clean `LVOS_v2` (`raw/lvos_v2/train.zip`):** **`420` clean videos** (`min=175, p25=235, med=274, p75=456, p90=623, max=2,280` frames; `420/420 >= 120`, `232/420 >= 240`) — already `1,324` long-stride `T=16` clips in `v7_t16_real` (`med stride 30.0`, `span 435`).
3. **Firewalled `MeViS v2` (`1,565` clean videos per `docs/mevisv2_firewall_report.json` — `97` leaks strictly excluded!):**
   - `1,542` vids `>= 16` fr (`98.5%`), **`1,369 >= 32` fr (`87.5%`)**, **`897 >= 48` fr (`57.3%`)**, **`758 >= 64` fr (`48.4%`)**, with **`80.5%` `obj >= 2` (`1,260` vids)** and **`54.2%` `obj >= 3` (`848` vids)**!

### 3.3 Exact `train_manifest_v10_t16_longsav.json` Build Spec (`21,620` `T=16` Clips, `~120 GB`, `~6.5 min` Build)

References all `60` clean `v7_t16_real` shards **in-place (`0 GB` copied, `0` `pvsg`!)** and appends `4` high-sibling `T=16` packs built via a single post-freeze script (`scripts/build_v10_t16_longsav.py`, `16` `spawn` workers, `CUDA_VISIBLE_DEVICES=""`):

| Component (`T=16, 512²`) | Clips | Shards | New Disk (`12.66 MB/clip`) | Est. Wall Time (`16` Cores) | Stride / Span & Sibling Spec |
|---|---:|---:|---:|---:|---|
| Base `train_manifest_v7_t16_real.json` | `12,140` *(in-place)* | `60` | **`0.0 GB`** | `0.0 min` | `33` clean datasets (`0` `pvsg`) preserved in-place |
| **`sav_long` (`T=16`)** | **`6,000`** | `30` | `76.0 GB` | `~4.5 min` *(seq PyAV / 3 sibs)* | 4-tier: `15%` `s=28..32+` (`span>=420` `linspace`), `35%` `s=20..24` (`300..360`), `30%` `s=12..16` (`180..240`), `20%` `s=8` (`120`); manual 3:1, `K=3` (`IoU<=0.05`) -> **`~98% K>=2 / ~95% K>=3`**, `~31%` natural reap! |
| **`mevisv2` (`T=16`, firewalled)** | **`2,400`** | `12` | `30.4 GB` | `~1.0 min` (`os.pread` tar) | Strictly `1,565` clean vids (`97` quarantined!), Multi-Stride `{1..4}` + `20%` full-video `linspace`, `K=3` (`~88% K>=2 / ~58% K>=3`)! |
| **`mots20` (`T=16`)** | **`480`** | `4` | `6.1 GB` | `~0.3 min` | `4` seqs (`MOT17-02/05/09/11`), `class=10` → `ignore_masks.bin`, `K=3..4` (`100%` sibs!) |
| **`vkitti2` (`T=16`)** | **`600`** | `15` | `7.6 GB` | `~0.7 min` | `5` scenes × `3` variants (`Camera_0`), `K=3` (`~96%` sibs!) |
| **Total `train_manifest_v10_t16_longsav.json`** | **`21,620` clips** (`37` ds) | **`121` shards** | **`~120.1 GB`** *(0.43% of 28 TB free!)* | **`~6.5 min`** | **Lifts `T=16` weighted `K>=2` `17% → ~58%` & `SA-V` `span` `120 → 300–480`!** |

**Verified KKT Sampling Preset (`v10_t16_longsav_balanced`, `sum == 1.000000000`):**
- `sav (short)`: **`13.00%`**, **`sav_long`: `16.00%`** (`29.00%` total `SA-V`!), `lvos_v2`: **`9.00%`** (`25.0%` combined real `T=16` long-stride!), `mosev2`: `8.00%`, `mevisv2`: `6.00%`, `lvvis`: `5.41%`, `burst`: `2.69%`, `mots20`: `2.00%`, `vkitti2`: `1.80%`, `davis2017`: `1.20%`, **Other-26 Custom Domains**: **`34.90%`**.

---

## 4. Complete Compliance-Verified Inventory of `/home/catid/video_data/` (Untapped Assets)

Every directory under `/home/catid/video_data/{raw,unified,extracted,teacher}` was audited directly from disk headers:

| Local Directory | Scale & Format | Already in `v9`? | Compliance Verdict | Gen 10 Action & ROI |
|---|---|---|---|---|
| **`unified/sav/train.jsonl` + `extracted/sav/sav_train`** | `50,215` clean MP4s (`642k` pixel tracks, `99.6% >=2` sibs) | Partial (`~21k` of `50.2k` vids) | **100% CLEAN** (`368` eval/custom blocked) | **P0:** Pack `6k` `sav_long` `T=16` (`stride 8..32`, `K=3`, `~98%` sibs) + optional `T=8` `K=3` expansion! |
| **`unified/coco/{lvis,coco}_train.jsonl` + `train2017`** | `100,170` LVIS (`1.27M` masks, **`71,504` imgs `>=3` clean objs!**) + `118k` COCO | Only `1.5%` tapped (`K=2` only) | **100% CLEAN** (`0` `val2017`, `0` `lvis_val`) | **P1:** Expand `lvis_pseudo` to **`K=3`–`4` shared-window multi-object** (`+3,000–4,500` clips) for Gen 10 Joint-Track & open-vocab tiny objects! |
| **`unified/{lvvis,mosev2,burst}/train.jsonl`** | `lvvis` `3,076` vids (`65.8% >=3`), `mosev2` `3,666` (`21.0% >=3`), `burst` `329` (`80.5% >=3`) | Legacy `v0/v6` (`0–1.7%` `K>=3`!) | **100% CLEAN** (strict `val_blocklist` filtered) | **P1:** Optional **`v10_k3_multitrack` add-on** (`~4,500` `T=8` + `~2,400` `T=16` shared `K=3` windows -> lifts `E[min(K,3)]` from `1.95× → ~2.45×`!). |
| **`raw/mevisv2/train`** | `1,565` clean firewalled vids (`80.5% >=2`, `54.2% >=3`, `758 >= 64` fr) | `T=8` (`4,812`), `0` `T=16` | **100% CLEAN** (`97` leaks quarantined in `docs/mevisv2_firewall_report.json`) | **P0:** Pack `2,400` `T=16` `K=3` clips into `v10_t16_longsav`! |
| **`raw/lvos_v2/train.zip`** | `420` clean vids (`175..2,280` fr, `100%` human masks) | `T=8` (`3,012`), `T=16` (`1,324`) | **100% CLEAN** | Already well-tapped (`stride_med=30` in `v7_t16`). |
| **`extracted/mose/train`** | `1,507` vids (MOSE v1) | **`1,507/1,507` (`100%`) ⊂ `mosev2/train`!** | Redundant (`0` net-new vids) | **SKIP** — strictly subsumed by `mosev2/train` (`3,666` vids). |
| **`raw/dam_sav/SAV`**, **`raw/plm_video_human_region`**, **`raw/sav_caption`** | `755 MB` DAM SA-V mask+caption JSON; `179k` PLM caption/rtloc parquets; CSVs | Captions on existing `SA-V` | Text/caption metadata only (`0` new videos/masks) | **SKIP** for sVOS pixel segmentation (no net-new clean mask tracks). |
| **`unified/{lasot,mot17,mot20,teamtrack,visdrone_vid}`**, **`raw/{vidstg,ytbb_labels}`** | `1,120` LaSOT, `124` TeamTrack, `56` VisDrone, `11` MOT17/20 (`masks == 0`!) | Not in `v9` (`MOTS20` already packed pixel masks for `MOT17`) | **BBOX-ONLY (`masks == 0`)** | **DO NOT USE FOR PIXEL VOS** — converting boxes to masks requires a forbidden teacher (`SAM 2.1`), and raw boxes hurt boundary `F`! *(Keep strictly out of pixel-mask VOS manifests.)* |
| **`raw/pvsg`**, **`raw/visor`**, **`raw/tao`**, **`raw/tao_test`**, **`teacher/box2mask_sam21L`** | Ego4D/EPIC/AVA/HACS/SAM2.1 teacher artifacts | **`0` clips (`100%` purged!)** | **STRICTLY FORBIDDEN (`AGENTS.md`)** | **HARD REJECT — NEVER TOUCH!** |

**Optional Future External Download Candidates (If Net-New Clean Pixel-Mask Video Data Is Desired Beyond Gen 10A):**
Strictly compliant, non-forbidden open pixel-mask VOS corpora cleanly disjoint from `Ego4D`/`EPIC`/`AVA`/`HACS`/`PVSG`/`TAO` (always gated by our classical 4-feature perceptual firewall against all 3 frozen eval manifests before packing):
1. **OVIS** (`607` heavy-occlusion multi-object train videos, `avg 5.8` objects/video, `296k` masks — directly boosts `K=3` Joint-Track + occlusion/reappearance!),
2. **YouTube-VOS 2019** (`3,471` train videos, `65` categories, dense multi-object pixel masks),
3. **VIPSeg** (`2,806` dense video panoptic segmentation train clips — huge `K=3..4` multi-object diversity!),
4. **BDD100K-MOTS / KITTI-MOTS** (clean pixel-mask multi-object driving tracks complementing `mots20`/`vkitti2`).

---

## 5. Ranked Gen 10 Data Execution Roadmap (Post-Gen-9B)

1. **Gen 10A Day-1 (`0 GB` Disk, `0 min` Build — Immediate!):** Wire `VOSMemmapDataset.read_multi_object_into(idx, K=3)` (using exact `data.py:585` 5-tuple CSR siblings) + `(B, K, T, H, W)` SymInt `gpu_vos_augment` on existing **`train_manifest_v9_mevis_lvis_longsav.json`** -> unlocks **`E[min(K, 3)] = 1.946×`** joint-track supervision immediately (`100% rgb_exact`, `100% IoU <= 0.05`)!
2. **Gen 10A Offline CPU Pack (`~6.5 min` on `16` cores, `~120 GB`):** Run `scripts/build_v10_t16_longsav.py` to build **`train_manifest_v10_t16_longsav.json`** (`21,620` `T=16` clips: `v7_t16_real` in-place + `6,000` `sav_long T=16` `stride 8..32` `K=3` + `2,400` firewalled `mevisv2 T=16` `K=3` + `480` `mots20` + `600` `vkitti2`), closing the `T=16` `SA-V` stride & sibling cliff for Stage-4 `T=16` Joint-Track polish!
3. **Gen 10B Optional `K=3` Multi-Object Refresh (`~4 min`, `~45 GB`):** Add `K=3` shared-window `T=8` shards for `lvvis` (`2,400`), `mosev2` (`1,800`), `burst` (`600`), and `lvis_pseudo` (`3,000` at `K=3`) -> pushes `E[min(K, 3)]` from **`1.95×` → `~2.45×`** across all major domains using 100% already-local authorized pixel masks!
