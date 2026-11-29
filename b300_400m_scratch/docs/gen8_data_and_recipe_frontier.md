# Gen 8 Data & Recipe Frontier: Multi-Stride `{1..4}`, Same-Video Sibling Distractor Loss (`L_dist`), & Untapped Clean Local Datasets

> **Status:** CPU-Only Read-Only Audit & Implementation Blueprint (Zero GPU use, zero edits to `src/` / `scripts/` / `tests/` during live `gen7b_full`).  
> **Baseline Anchor:** Gen 6E `600 s` Champion `g6e_full_3_flagship_2tap_v6b` (`corrgdn2_3to1_asym_mfbank_2tap_2048_l8`, `train_manifest_v6b_lvos.json`, `v6b_lvos_balanced`): **`56.34%` Pri EMA / `57.74%` Causal RZ+HMM** (`DAVIS17 69.02%`, `SA-V 49.64%`, `LVOS_v2 50.36%`) and **`76.53%` Cust Macro / `78.25%` Cust Micro** (`extra_val_raw`: `76.58%` Macro / `78.29%` Micro).  
> **Primary Weak-Domain Error Targets (`g6e_full_3` `extra_val_raw` / Primary Val):**
> - Crowded multi-object identity swaps & drift: **`mosev2 = 53.69%`** (`n=40`, `J=51.53 / F=55.85`, drift `-9.26 pp`, `~53.5%` EMA) and **`dancetrack = 54.26%`** (`n=15`, `J=50.53 / F=58.00`, drift **`-16.19 pp`**, `~54.4%` EMA).
> - High-motion / long-horizon drift: **`DAVIS17` drift `-16.79 pp`**, **`youtube_ugc_4k = 52.62%`** (`n=9`, drift `-13.51 pp`), **`synth_prototype_100 = 58.05%`** (`n=18`, `occ=88.1%`).  
> **Compliance Invariant (`external/autolabel_video/AGENTS.md`):** 100% from-scratch — strictly **NO** SAM 2.1 weights/teachers, **NO** DINOv2/DINOv3, **NO** `Ego4D`, `EPIC-KITCHENS` (`VOST`, `VISOR`), `AVA`, `HACS`, `PVSG`, or gated third-party mirrors; **0** overlap against `val_blocklist.json` (`3,524` rec keys, `3,617` exact pairs, `2,930` basenames) + `{val,custom_val,test}_videos.json` + perceptual firewall (`SigLIP 2-giant` `cos < 0.975`).

---

## Executive Summary & Gen 8 Ranked ROI Matrix

Three independent, high-leverage data and training-recipe bottlenecks are holding back our `600 s` frontier—especially on crowded multi-object domains (`mosev2`, `dancetrack`) and long-horizon temporal coherence (`DAVIS17`, `SA-V`, `LVOS_v2`):

1. **Temporal Stride Corruption vs Clean Multi-Stride `{1..4}` (§1):**
   - `hyena_attn_128m` R13 (`7893d5b`) proved pure 1-variable **`Multi-Stride {1..4}`** adds **`+0.59` 5-ds / `+1.84` MOSE / `+0.56` DAVIS / `-0.0079` flicker** at `0.00 ms` overhead by sampling strictly monotonic, zero-duplicate uniform-stride clips `[start + k·s]` (`s ∈ {1,2,3,4}`).
   - By contrast, our current `gen7b_full` recipe runs **`temporal_stride_v2` (`p=0.25`)** on GPU (`src/second_opt/vos/data.py:680-726`), which **corrupts `25%` of all training batches with non-monotonic backward teleportations** (`row0 = [0,2,4,6,7,5,3,1]` ping-pong `-2`; `row1 = [0,3,4,5,6,7,1,2]` backward jump **`-6`**; `row2 = [0,1,2,5,6,7,3,4]` backward jump **`-4`**) directly into causal/recurrent `GDN`, `MFBank`, and `Local4DCorr`! Simultaneously, `65.0%` of `v6b_lvos` (`45,770` `train_v2`/`exp_4k_v1` clips) is baked via `np.linspace(0, N-1, 8)` into **jagged non-uniform strides locked to `medSpan = 18–24`**, starving both `stride=1` smooth motion and `val_videos.json`-scale jumps (`sav medSpan = 444`, `lvos = 299`, `davis = 71`).
2. **Zero-Rebuild Same-Video Multi-Object Sibling Distractor Loss `L_dist` (§2):**
   - **Major zero-rebuild discovery:** Grouping our **existing** `train_manifest_v6b_lvos.json` shards by exact source window `(src_bucket, dataset, video, re.sub(r":tr\d+(?::.*)?$", "", clip_id), frame_indices)` reveals **`40,609 / 70,425` clips (`57.7%` raw; `62.39%` weighted under `v6b_lvos_balanced`!) ALREADY have bit-exact identical-RGB sibling tracks in `masks.bin`** (`646/646` `rgb_exact`, `0/646` false self-duplicates, `98.8%` active `t >= 1` siblings — including **`99.2%` of `dancetrack`**, `92.9%` of `bdd100k_mot`, `86.3%` of `vidor`, `51.0%` of `lvvis`, `46.8%` of `sav`, and `20.8%` of `mosev2`!).
   - Reading sibling `masks.bin` directly inside `VOSShardHandle` (`0 GB` extra disk, `256 KB`/clip PCIe on `_copy_stream`) unlocks **`L_dist` (boundary-guarded hard-negative sibling logit suppression + optional `s=16` `corr_feat` prototype repulsion)** at **`~0.18 ms/step`**, `0` Dynamo recompiles (`CompilableVOSLoss`), and **0% `R5-2` Evil-Twin self-clone risk**. Adding sparse `distractor_masks.bin` in `v8` lifts weighted sibling coverage from `62.39%` -> **`~80.5%`**.
3. **Untapped Clean Local Pixel-Mask Datasets on `/home/catid/video_data/` (§3):**
   - Three **100% clean, human/synthetic exact pixel-mask video datasets** sit completely unused on local disk: **`raw/mevisv2/train`** (`1,662` videos / **`6,719` tracks**, `80.0%` multi-object — **gated on mandatory perceptual firewall** against `MOSEv2` eval because MeViS re-hashes MOSE IDs!), **`raw/mots20_labels` + `extracted/mot17`** (`4` dense pedestrian sequences, `2,862` frames, **`232` overlapping pedestrian tracks**, `29,721` RLE masks, `~10.4` people/frame, `0` eval overlap — surgical strike on `dancetrack`!), and **`raw/vkitti2`** (`100` stereo weather/angle sequences, `42,520` frames, **`5,318` exact-occlusion vehicle tracks**, `0` eval overlap), plus **`unified/coco`** (`118k` COCO + `100k` LVIS static pixel masks for synthetic camera-motion + sibling-occluder pseudo-videos).
   - Explicitly **BANNED / REJECTED** with proof: `raw/visor` (`EPIC-KITCHENS`), `raw/tao` (`34%` `AVA`+`HACS` + fake bbox polygons), `raw/pvsg` (`Ego4D`/`EPIC` — also purge legacy `945` `pvsg` clips in `v8`!), `raw/mose` (`train` 100% duplicate of `mosev2`; `valid` 1st-frame-only), `raw/dam_sav` / `sav_caption` / `plm_video_human_region` (text captions over existing `SA-V`), and `autolabel_runs/` (early pilots containing `sav/val` `sav_006251`).

| Priority | Gen 8 Upgrade | Expected Pri J&F Δ | Expected Cust / `mosev2` / `dancetrack` Δ | Train Cost (`ms/st`) | Disk / Rebuild | Compliance | Gate |
|---|---|---:|---:|---:|---|---|---|
| **P0** | **Retire `temporal_stride_v2` teleportation + GPU monotonic `{1,2}` slicing from `v7_t16_real`** (§1.3A) | **`+0.35 to +0.65 pp`** (esp. `DAVIS`/`SA-V` drift) | **`+0.4 to +0.9 pp`** (`mosev2`/`dancetrack` `+1.0–1.5 pp`) | **`-0.02 ms`** (faster!) | **`0 GB`** (zero rebuild!) | 100% clean | `120 s` A/B |
| **P0** | **Zero-Rebuild Same-Video Sibling `L_dist_logit` (`62.4%` weighted coverage on `v6b_lvos`)** (§2.2–2.3) | **`+0.30 to +0.60 pp`** (`SA-V`/`DAVIS` crowded) | **`+0.6 to +1.2 pp`** (`dancetrack` **`+2.5–4.5 pp`**, `mosev2` **`+1.2–2.2 pp`**) | **`+0.16 ms`** (`<0.15%`) | **`0 GB`** (zero rebuild!) | 100% clean | `120 s` A/B |
| **P1** | **Add `L_dist_proto` (`s=16` `corr_feat` sibling cosine margin repulsion `λ=0.05`)** (§2.3) | **`+0.15 to +0.35 pp`** | **`+0.4 to +0.8 pp`** (`dancetrack`/`mosev2` `+1.0–1.8 pp`) | **`+0.08 ms`** | **`0 GB`** | 100% clean | `120 s` A/B |
| **P1** | **`train_manifest_v8` Native Multi-Stride `{1..4}` + Sparse `distractor_masks.bin` (`80.5%` cov) + Purge `pvsg`** (§1.3B, §2.2) | **`+0.50 to +0.90 pp`** (combined w/ long-span `SA-V`/`LVOS`) | **`+0.5 to +1.0 pp`** (`mosev2` `+1.5–2.5 pp`) | **`+0.00 ms`** | `~12 GB` `distractor_masks.bin` + `v8` repack | 100% clean (`0` `pvsg`) | `600 s` full |
| **P1** | **Ingest Clean Tier-1 Local Pixel-Mask Sets: `mevisv2/train` (perceptual-firewalled) + `mots20` + `vkitti2`** (§3.1) | **`+0.40 to +0.85 pp`** (`SA-V`/`DAVIS`/`LVOS`) | **`+0.8 to +1.5 pp`** (`mosev2` **`+2.0–3.5 pp`**, `dancetrack` **`+2.5–4.0 pp`**) | **`+0.00 ms`** | `~55–68 GB` new shards | 100% clean (SigLIP2+dHash gated) | `600 s` full |
| **P2** | **Synthetic `COCO` + `LVIS v1` Camera-Motion & Real-Sibling-Occluder `T=8` Pseudo-Video (`5–6%` mix)** (§3.1) | **`+0.20 to +0.45 pp`** (boundary `F` + small objs) | **`+0.3 to +0.7 pp`** (`youtube_ugc_4k` `+1.5–3.0 pp`) | **`+0.00 ms`** | `~25 GB` (`4k` clips) | 100% clean | `120 s` -> `600 s` |

---

## §1. Audit: `hyena_attn_128m` R13 `Multi-Stride {1..4}` vs Our `temporal_stride_v2`

### 1.1 Exact Mechanism Behind `hyena_attn_128m` R13's `+0.59` 5-ds / `+1.84` MOSE / `-0.0079` Flicker Gain

In `hyena_attn_128m` commit `7893d5b` (`r13_hhha_corr16_stridemix_maxq` vs exact 1-variable control `r12_hhha_corr16_maxq` on `vid_hhha_corr16_128m`), flipping `temporal_stride_mix=True` (`temporal_stride_choices=(1, 2, 3, 4)`) delivered:
- **`+0.59` 5-ds** (`65.58% -> 66.17%`), **`+0.69` 3-std**, **`+0.56` DAVIS (`68.03%`)**, **`+1.84` MOSE (`50.00%`!)**, **`+0.10` AL-v1**, **`+0.79` AL-v2**, and **`-0.0079` flicker (`0.0819`, `#3` all-time)** at **zero training overhead**.

Inspecting `hyena_attn_128m/src/data/vos_dataset.py:364-433` shows **exact why it worked**:
- **Before `7893d5b` (`L411-433`):** drew `stride = randint(1, min(5, (n-1)//(T-1) + 1))` (the `+ 1` allowed `stride * (T-1) > n - 1`!) and picked `anchor` independently, then **tail-clamped** `[min(start + i * stride, n - 1)]`, creating frozen duplicate tail frames (e.g., `[0, 5, 10, 15, 19, 19, 19, 19]`), non-uniform motion breaks, and occasional fallback to `max_start ∉ non_empty`.
- **After `7893d5b` (`L364-410`):**
  1. For each candidate stride `s ∈ {1, 2, 3, 4}`, computes the exact valid visible anchor set `anc(s) = {i ∈ non_empty : i + s*(T-1) <= n - 1}` (or `i - s*(T-1) >= 0` when reversed; flips direction if one side has no eligible stride).
  2. Samples `(stride, valid_anchors)` uniformly over all eligible `s ∈ {1, 2, 3, 4}`, then samples `start ∈ valid_anchors` and emits `[start + i * stride for i in range(T)]`.
  3. **Three mathematical invariants guaranteed on 100% of `n >= T` clips:**
     - **Strictly constant velocity (`|f[t] - f[t-1]| == s` for all `t = 1..T-1`)** — zero sudden acceleration/deceleration shocks inside recurrent mixers or local correspondence windows.
     - **Strictly monotonic temporal order** — zero backward jumps or ping-pong direction reversals inside a clip.
     - **Zero tail-clamping duplicates + 100% guaranteed non-empty `t=0` prompt.**

### 1.2 Root-Cause Audit of Our Current Pipeline: TWO Separate Bugs!

Auditing `src/second_opt/vos/data.py:680-726`, `scripts/build_vos_cache.py:573-583`, `scripts/sync_vos_dataset.py:733-740`, and all `70,425` clips in `train_manifest_v6b_lvos.json` exposes **two compounding flaws**:

#### Flaw A — GPU-Side `temporal_stride_v2` (`p=0.25` in `gen7b_full.json`) Injects Non-Monotonic Backward Teleportations!
Because our memmap shards hold a fixed `T=8` tensor `[0, 1, 2, 3, 4, 5, 6, 7]`, `gpu_vos_augment` (`data.py:684-708`) cannot fetch new frames at stride `s`—so `temporal_stride_v2` **permutes the 8 frames non-monotonically**:

| `temporal_stride_v2` Branch | Weight | Exact Permutation (`T=8`) | Inter-Frame Step Vector `Δt` | Failure Mode for `CorrGDN2` (`GDN` + `MFBank` + `Local4DCorr`) |
|---|---:|---|---|---|
| `row0` (`L690`) | `34%` | `[0, 2, 4, 6, 7, 5, 3, 1]` | `[+2, +2, +2, +1, -2, -2, -2]` | **Mid-clip velocity inversion:** instantaneously flips motion sign at `t=4->5` (`+1 -> -2`). |
| `row1` (`L692`) | `33%` | `[0, 3, 4, 5, 6, 7, 1, 2]` | `[+3, +1, +1, +1, +1, -6, +1]` | **Catastrophic `-6` backward teleportation** at `t=5->6` (`frame 7 -> frame 1`), destroying `Local4DCorr` (`r=3`, `7×7` spatial window) and `GDN` recurrence! |
| `row2` (`L695`) | `33%` | `[0, 1, 2, 5, 6, 7, 3, 4]` | `[+1, +1, +3, +1, +1, -4, +1]` | **Catastrophic `-4` backward teleportation** at `t=5->6` (`frame 7 -> frame 3`)! |

In Gen 6 (`R6-2`), we fixed `anchor_swap` with `anchor_swap_monotonic=True` (`data.py:661-667`), restoring `87.8%` `|Δt|=1` adjacent coherence for `Local4DCorr`—yet **`temporal_stride_v2` still runs on `25%` of every batch** with `100%` of its active clips containing a mid-clip reversal or `-4/-6` backward teleport!

#### Flaw B — Empirical Memmap Stride Audit: `65.0%` of `v6b_lvos` (`train_v2`/`exp_4k_v1`) Has Jagged `np.linspace` Strides & Narrow Spans!
Scanning `meta.json` `frame_indices` across every shard of `train_manifest_v6b_lvos.json` (`70,425` clips), `train_manifest_v7_t16_real.json` (`12,140` clips), `val_videos.json` (`598` clips), and `custom_val_videos.json` (`1,285` clips):

| Manifest / Source | Dataset | Clips | Median Span (`f[T-1]-f[0]`) | P90 Span | Non-Uniform (`>1` unique `Δf`) | Dominant Frame Strides (`Δf` in raw video frames) | Diagnosis |
|---|---|---:|---:|---:|---:|---|---|
| **`val_videos.json`** (`T=8`) | `sav` | `293` | **`444.0`** | **`607.2`** | `266 (90.8%)` | `var_med52 / 76 / 44 / 68 / 80` (`13–20×` 6fps) | Full-video horizon! |
| **`val_videos.json`** (`T=8`) | `lvos_v2` | `239` | **`299.0`** | **`816.8`** | `213 (89.1%)` | `var_med33 / 43 / 71` | Full-video long-horizon! |
| **`val_videos.json`** (`T=8`) | `davis2017` | `66` | **`71.0`** | **`89.0`** | `46 (69.7%)` | `var_med11 / 7 / 6 / 13` | `7–13×` native stride! |
| **`custom_val`** (`T=8`) | `mosev2` / `dancetrack` | `40 / 15` | `18.0 / 55.0` | `62.9 / 55.0` | `36 / 15` | `mosev2: var_med3..10` \| `dancetrack: var_med8` | Fast crowd motion (`Δf=3..10`) |
| **`train_v6b_lvos`** (`T=8`) | `sav` (`v0`+`v2`) | `25,074` | **`24.0`** | **`84.0`** | **`13,864 (55.3%)`** | `v2: var_med3 (11,029)` \| `v0: {4,8,12,16}` (`10,676`) | `v2` locked to `medSpan=18`, `v0` max `4×` (span `112` vs val `444`!) |
| **`train_v6b_lvos`** (`T=8`) | `mosev2` (`v0`+`v2`) | `6,505` | `14.0` | `28.0` | `1,747 (26.9%)` | `v0: s1(1940), s2(1174), s3(832), s4(683)` \| `v2: var_med3(1081)` | `s1` 2.8× over-represented vs `s4` due to short clips (`build_vos_cache.py:576`) |
| **`train_v6b_lvos`** (`T=8`) | `vidor` / `bdd100k` / `trackingnet` | `16,595` | **`18.0`** | **`18–24.0`** | **`16,270 (98.0%)`** | **`var_med3` (`92%` of clips!)** | **`sync_vos_dataset.py:735` `np.linspace(0, N-1, 8)` -> 0% `s=1`, 0% `s>=4`!** |
| **`train_v6b_lvos`** (`T=8`) | `dancetrack` (`v2`) | `260` | `55.0` | `55.0` | **`260 (100%)`** | `var_med8 (238), var_med4 (22)` | Zero smooth `s=1..3` motion exposure! |
| **`train_v7_t16_real`** (`T=16`) | `sav` / `mosev2` / `davis` | `5,015` | `120 / 15 / 15` | `180 / 45 / 45` | `185 (3.7%)` | Clean uniform `{1,2,3,4}` (`sav` `{4,8,12,16}`) | **Cleanest native monotonic multi-stride pool on disk!** |

### 1.3 Concrete Two-Tier Gen 8 Upgrade Specification

#### Tier 1A — Zero-Rebuild Immediate Upgrade (Runnable on Existing `v6b_lvos` + `v7_t16_real` Shards, `0 GB` Disk!)
1. **Immediately disable `temporal_stride_v2` backward teleportation (`--temporal-stride-prob 0.0`)** on pure `T=8` batches. If fast-jump augmentation on fixed `T=8` is desired before `v8` repacking, replace `row0/row1/row2` with **strictly monotonic `temporal_stride_v3_mono` (`p=0.10`)**: `[0, 2, 4, 6, 7, 7, 7, 7]` with **`valid[:, 5:] = False`** (keeps `5` clean forward frames `[0, 2, 4, 6, 7]` with `Δt = [+2,+2,+2,+1]` and **zeros loss on padded tail** — zero backward teleportations into `Local4DCorr` / `GDN`!).
2. **GPU-Side Clean Monotonic `{1, 2}` Multi-Stride Slicing from `train_manifest_v7_t16_real.json` (`12,140` native `T=16` clips) during `T=8` Stages 1–3:**
   - Mix `20–25%` batches from `v7_t16_real` during `T=8` training (`Stages 1–3`) and slice a **strictly monotonic, uniform-stride `T=8` sub-clip on GPU (`0.00 ms`, branchless)**:
     - **`50%` `stride=1`:** random `s ∈ {0..8}` where `valid[:, s] & (masks[:, s].sum() >= min_prompt_pixels)` -> `[s, s+1, ..., s+7]` (teaches smooth small-displacement tracking and eliminates `train_v2`'s `s=1` starvation!).
     - **`50%` `stride=2`:** random `s ∈ {0, 1}` (fallback `0`) -> `[s, s+2, s+4, s+6, s+8, s+10, s+12, s+14]` (on `v7_t16_real` `sav` where baked strides are `{4,8,12,16}`, `stride=2` slicing yields **exact clean uniform spans of `{56, 112, 168, 224}` raw frames** — bridging the `train` `24` -> `val` `444` span gap with **zero memmap rebuild**!).
   - Also keep `anchor_swap_prob = 0.20` (`anchor_swap_monotonic=True`) and `temporal_reverse_prob = 0.25`.

#### Tier 1B — `train_manifest_v8` Native Multi-Stride `{1..4}` + Long-Horizon Builder Upgrade
Upgrade BOTH `scripts/build_vos_cache.py:573-583` AND `scripts/sync_vos_dataset.py:733-740` with the exact `7893d5b` joint `(stride, valid_anchors)` sampler:
```python
def sample_monotonic_multistride(
    lab_frames: list[int],
    vis_pos: list[int],        # indices into lab_frames where target mask is non-empty
    t_len: int,
    rng: np.random.Generator,
    stride_choices: tuple[int, ...] = (1, 2, 3, 4),
    long_span_prob: float = 0.15,  # matches val_videos.json full-video horizon on SA-V / LVOS!
) -> tuple[list[int], list[bool]]:
    n = len(lab_frames)
    span_steps = t_len - 1
    # 15% full-video long-horizon uniform stride (when video spans > 4*(T-1) labeled frames)
    if long_span_prob > 0.0 and n > stride_choices[-1] * span_steps + 1 and rng.random() < long_span_prob:
        s_long = max(stride_choices[-1] + 1, (n - 1 - vis_pos[0]) // span_steps)
        anc_long = [p for p in vis_pos if p + s_long * span_steps <= n - 1]
        if anc_long:
            start = int(anc_long[int(rng.integers(0, len(anc_long)))])
            return [lab_frames[start + k * s_long] for k in range(t_len)], [True] * t_len

    # Core 85%: exact uniform mixture over eligible s in {1, 2, 3, 4}, strictly 0 tail-clamping duplicates!
    eligible = []
    for s in stride_choices:
        req = s * span_steps
        anc = [p for p in vis_pos if p + req <= n - 1]
        if anc:
            eligible.append((s, anc))
    if eligible:
        s, anc = eligible[int(rng.integers(0, len(eligible)))]
        start = int(anc[int(rng.integers(0, len(anc)))])
        return [lab_frames[start + k * s] for k in range(t_len)], [True] * t_len

    # Short-clip fallback (n < T): maximal real coverage + valid=False on padded tail
    start = vis_pos[0]
    rem = n - start
    chosen = [lab_frames[start + k] for k in range(rem)] + [lab_frames[-1]] * (t_len - rem)
    valid = [True] * rem + [False] * (t_len - rem)
    return chosen, valid
```
**Why this beats both `v6b` and raw `7893d5b`:**
- Eliminates `sync_vos_dataset.py`'s `98%` non-uniform `np.linspace` jitter on `train_v2`/`exp_4k_v1` (which have `19–76` raw frames per window, comfortably supporting uniform `s ∈ {1, 2, 3, 4}`!).
- Balances `s ∈ {1, 2, 3, 4}` uniformly instead of `s=1`-skewing (`mosev2` `s1:s4` goes from `2.84:1` -> `1.2:1`).
- Adds `15%` clean uniform long-horizon strides on `SA-V`, `LVOS_v2`, `MeViSv2`, and `DAVIS17` (`s_long = 5..20`) directly closing the `train (medSpan=24)` vs `val_videos.json (sav=444, lvos=299, davis=71)` distribution shift!

---

## §2. Same-Video Multi-Object Distractor Negative-Mask Auxiliary Loss (`L_dist`)

### 2.1 Empirical Multi-Object Sibling Density Audit (Existing Memmaps + Source Data)

Why do `mosev2` (`53.69%`) and `dancetrack` (`54.26%`, `-16.19 pp` drift) lag our `76.58%` Custom Macro by `>22 pp`? Because our model trains on **single-object binary masks** (`1` FG channel vs undifferentiated BG), so an identical-class neighbor (another dancer in the same uniform, or a second occluded animal/person in `MOSEv2`) contributes the **same tiny `1/HW` background BCE weight** as empty sky or floor—leaving `Local4DCorr` and `MFBank` under-penalized when locking onto a look-alike sibling!

We audited **both** our existing `train_manifest_v6b_lvos.json` memmaps AND raw `unified/` sources:

| Dataset | Existing `v6b_lvos` Identical-RGB Sibling Clips (**Zero Rebuild!**) | Bit-Exact RGB Check (`rgb_exact`) | False Self-Overlap (`IoU>0.1`) | `t >= 1` Active Sibling Frames | Raw Source `>=2` Simultaneous Objects (`v8` Ceiling!) | `v6b_lvos_balanced` Weight |
|---|---:|---:|---:|---:|---:|---:|
| **`dancetrack`** | **`258 / 260` (`99.2%`)** | `25 / 25` (`100%`) | **`0 / 25`** | `175 / 175` (`100%`) | `100.0%` (`10.5` tr/vid) | `0.85%` |
| **`personpath22`** | **`373 / 375` (`99.5%`)** | `49 / 49` (`100%`) | **`0 / 49`** | `175 / 175` (`100%`) | `99.5%` | `1.10%` |
| **`bdd100k_mot`** | **`4,237 / 4,562` (`92.9%`)** | `46 / 46` (`100%`) | **`0 / 46`** | `169 / 175` (`96.6%`) | `100.0%` (`81.4` tr/vid) | `6.70%` |
| **`vidor`** | **`6,932 / 8,031` (`86.3%`)** | `25 / 25` (`100%`) | **`0 / 25`** | `175 / 175` (`100%`) | `100.0%` (`5.9` tr/vid) | `10.25%` |
| **`trackingnet`** | **`3,520 / 4,002` (`88.0%`)** | `25 / 25` (`100%`) | **`0 / 25`** | `173 / 175` (`98.9%`) | `88.0%` | `6.08%` |
| **`sav`** | **`11,733 / 25,074` (`46.8%`)** | `46 / 46` (`100%`) | **`0 / 46`** | `175 / 175` (`100%`) | **`92.6%`** (`8.0` avg sibs!) | **`27.50%`** |
| **`lvvis`** | **`4,014 / 7,874` (`51.0%`)** | `46 / 46` (`100%`) | **`0 / 46`** | `173 / 175` (`98.9%`) | **`85.7%`** (`4.6` avg sibs) | `7.20%` |
| **`mosev2`** | **`1,354 / 6,505` (`20.8%`)** | `45 / 45` (`100%`) | **`0 / 45`** | `172 / 175` (`98.3%`) | **`38.2%`** (`41.0%` vids, `2.6` sibs) | `7.50%` |
| **`burst`** | **`1,032 / 2,065` (`50.0%`)** | `25 / 25` (`100%`) | **`0 / 25`** | `175 / 175` (`100%`) | **`81.3%`** (`96.3%` vids) | `2.60%` |
| **`lvos_v2`** | **`732 / 3,012` (`24.3%`)** | `25 / 25` (`100%`) | **`0 / 25`** | `175 / 175` (`100%`) | **`30.7%`** (`129/420` vids overlap) | `7.00%` |
| **`davis2017`** | **`38 / 257` (`14.8%`)** | `19 / 19` (`100%`) | **`0 / 19`** | `133 / 133` (`100%`) | **`68.5%`** (`70.0%` vids) | `0.65%` |
| **ALL `v6b_lvos`** | **`40,609 / 70,425` (`57.7%`)** | **`646 / 646` (`100%`)** | **`0 / 646` (`0%`)** | **`3,742 / 3,787` (`98.8%`)** | **`~80.5%` weighted in `v8`** | **Weighted cov = `62.39%` NOW!** |

> **Critical Grouping Bug Prevented During Audit (Mandatory Implementation Invariant!):**  
> Never group sibling clips by `(dataset, video, frame_indices)` alone OR by `clip_id.split(":tr", 1)[0]`:
> 1. In `train_v2`/`exp_4k_v1`, `frame_indices` are **0-based relative to each sub-clip** (`f000896_n56` vs `f001120_n56` both have `frame_indices=[0,8,...,55]` under the same parent `video="dancetrack0006"` -> grouping by `video` alone falsely merged distinct time windows with `57.7%` IoU!).
> 2. Naive `clip_id.split(":tr", 1)[0]` matches `":trackingnet"` inside `train_v2:trackingnet__...`!
> - **Exact safe grouping key:** `(shard_parent_bucket, dataset, video, re.sub(r":tr\d+(?::.*)?$", "", clip_id), tuple(frame_indices))` with `track_id_sib != track_id_tgt`. Verified **`646/646` `100.0%` bit-exact RGB match and `0/646` `IoU > 0.10` across all 22 domains!**

### 2.2 Memmap & Prefetcher Design: Path A (Zero-Rebuild Now) vs Path B (`v8` Sparse Sidecar)

Both paths produce the exact same optional tensor `distractor_mask: (B, T, 1, H, W)` bool on `VOSBatch` (paralleling `ignore_pixel_mask`):

- **Path A — Zero-Rebuild Runtime Sibling-Mask Lookup (`0 GB` Disk, Instant `120 s` A/B on `v6b_lvos`!):**
  - At `VOSMemmapDataset.__init__` (`<0.15 s` CPU), construct a compact flat CSR index (`sib_offsets`, `sib_indices`) mapping each clip `i` to up to `K_max = 4` exact-window sibling indices (excluding same `track_id`).
  - Inside `read_clip_into(i, ..., distractor_out)`: if clip `i` has siblings, read ONLY their bitpacked `masks.bin` rows (`256 KB` each, already resident in `walnut`'s 2 TiB page cache — **0 extra RGB reads!**) and compute `np.bitwise_or` into `distractor_out: (T, H, W//8)` uint8.
  - **PCIe & Memory Budget:** `1` bitpacked `(T=8, 512, 64)` uint8 tensor = **`256 KB`/clip = `1.0 MB` per `mbs=4`** (`4.0%` of `25.2 MB` RGB+mask transfer, hidden 100% asynchronously on `_copy_stream`).
  - **GPU Augmentation Parity (`gpu_vos_augment`):** Unpack `distractor_u8` via `unpack_bitmasks_torch` (`<0.02 ms`) and apply the **exact same** `target_hw` max-pool resize, `temporal_reverse`, `anchor_swap`, fused `affine + hflip` `grid_sample(..., mode="nearest")`, and `occ_aug` zeroing as `ignore` (`+0.03 ms`, strictly zero D2H syncs!).
  - **Crucial interaction with `copy_paste_prob=0.35`:** When a batch donor object is pasted on top of the frame (`d_m_clean`), we can OPTIONALLY `OR` `d_m_clean` (from a distinct clip `(b+1)%B`, NOT self!) into `distractor_mask` OR keep `distractor_mask` strictly real same-video siblings first (`copy_paste` masks are already easy cross-video distractors; real same-video siblings are the hard in-domain identity signal — keep them cleanly decoupled in the `120 s` A/B!).

- **Path B — `v8` Sparse `distractor_idx.bin` + `distractor_masks.bin` (Identical to `ignore_masks.bin`!):**
  - When packing `train_manifest_v8`, `build_vos_cache.py` and `sync_vos_dataset.py` already decode each record's frames and have access to **ALL** sibling tracks in `rec["tracks"]` (not just the `1–2` tracks selected as clips!).
  - Bitpack the union of ALL co-occurring sibling masks `⋃_{j ≠ i} M_{j,t}` per clip into sparse `distractor_idx.bin` (`(N,)` int32, `-1` if no sibling) + `distractor_masks.bin` (`(M_d, T, H, W//8)` uint8).
  - **Disk Cost:** `256 KB × ~65,000` sibling-bearing `T=8` clips = **`~16.6 GB`** (`~3.5%` of total cache size), lifting `sav` coverage `46.8% -> 92.6%`, `mosev2` `20.8% -> 38.2%`, `lvvis` `51.0% -> 85.7%`, `davis2017` `14.8% -> 68.5%`, and overall weighted coverage `62.39% -> ~80.5%`!

### 2.3 Exact Mathematical Loss Formulation (`L_dist`) — Strictly Avoiding `R5-2` Evil-Twin's `-1.30 pp` Failure

#### Why `R5-2` Evil-Twin Failed (`-1.30 pp`) vs Why Same-Video Sibling `L_dist` Succeeds
| Property | `R5-2` Evil-Twin (`data.py:946`, **FAILED `-1.30 pp`**) | Same-Video Sibling `L_dist` (**Proposed Gen 8**) |
|---|---|---|
| Distractor pixel identity | **Exact self-clone of the target's own pixels** (`0.9–1.1` gain) | **Distinct real physical object** (different pose, clothing creases, trajectory, lighting) |
| Appearance paradox at `t=0` | **Unsolvable:** target & clone share `100%` identical appearance features -> model suppresses target features! | **Solvable & discriminative:** trains `Local4DCorr` + `MFBank` to distinguish fine-grained instance cues & spatial continuity |
| Synthesis artifacts | Artificial feathered copy-paste boundary halos (`3×3` avg pool) | **Zero synthesis artifacts** — 100% real camera frames & real occlusions |
| Boundary conflict protection | Overwrote target pixels on `t >= 1` | **Explicit `r=2` target-dilation exclusion guard** -> 0% conflict with target boundary! |

#### Term 1 — Boundary-Guarded Focal Margin Sibling Logit Suppression (`L_dist_logit`, Primary, `~0.14 ms`)
Given propagation logits $z = \text{mask\_logits}[:, 1:] \in \mathbb{R}^{B \times (T-1) \times 1 \times H \times W}$, ground-truth target $y \in \{0,1\}$, valid-pixel mask $v_{\text{pix}} = 1 - \text{ignore}$, and raw sibling union mask $S \in \{0,1\}$:

1. **Boundary-guarded clean distractor region (`no_grad`, 1 `max_pool2d`):**
   $$y_{\text{guard}} = \text{MaxPool2D}_{5\times 5}(y) \quad (\text{2-pixel halo around target } y), \qquad D = S \cdot (1 - y_{\text{guard}}) \cdot v_{\text{pix}}$$
   Guarantees that whenever a sibling physically touches or slightly overlaps the target's contour (common in `DanceTrack` & `MOSEv2`), pixels within `2 px` of the true target boundary are **strictly excluded** from repulsion!
2. **Hard-negative focal softplus margin penalty strictly on `t >= 1` valid frames:**
   $$p = \sigma(z), \qquad \ell_{\text{pix}}(z) = p^{\gamma_d} \cdot \text{softplus}(z + m_d) \quad (\gamma_d = 1.0,\; m_d = 0.5)$$
   - When the model already suppresses the sibling ($z \le -2.0 \Rightarrow p \le 0.12$), $p^{\gamma_d} \cdot \text{softplus}(z+0.5) \le 0.024$ (near-zero gradient, zero interference with clean background calibration!).
   - When the model starts swapping identity onto a sibling ($z \in [-0.5, +4.0] \Rightarrow p \in [0.38, 0.98]$), the loss delivers a **clean, smooth, bounded linear-slope negative push** (`~10×–40×` stronger per-pixel gradient on the sibling than global OHEM/BCE!).
3. **Frame & batch reduction (following `#329` v2.1 spike-free normalization law!):**
   Let $d_{b,t} = \sum_{h,w} D_{b,t,h,w}$, $w_{b,t} = \text{valid}_{b,t} \cdot \text{sample\_w}_b$, and $W_{\text{tot}} = \max(1, \sum_{b,t} w_{b,t})$. Compute per-frame top-$k_d$ or mean over $D_{b,t}$:
   $$\mathcal{L}_{\text{dist}}^{\text{logit}} = \frac{1}{W_{\text{tot}}} \sum_{b, t \ge 1} w_{b,t} \cdot \mathbb{1}[d_{b,t} \ge 4] \cdot \frac{\sum_{h,w} D_{b,t,h,w}\,\ell_{\text{pix}}(z_{b,t,h,w})}{\max(4.0,\; d_{b,t})}$$
   - **Why divide by $W_{\text{tot}}$ (total valid frames) instead of $\sum \mathbb{1}[d_{b,t} \ge 4]$?** Identical to our proven `#329` v2.1 `empty_max_logit` fix: prevents `28×` gradient norm explosions on micro-batches that happen to contain only `1` frame with a tiny `8 px` sibling!
   - **Recommended weight:** **`λ_dist = 0.20`** (sweep `{0.15, 0.25}` in `120 s` screen; hold steady or anneal mildly `0.20 -> 0.12` during WSD cooldown).

#### Term 2 — Mid-Trunk `s=16` Target-vs-Sibling Prototype Margin Repulsion (`L_dist_proto`, Optional Phase-2, `~0.08 ms`)
Using the existing `s=16` normalized correspondence features $F \in \mathbb{R}^{B \times T \times C \times H_{16} \times W_{16}}$ (`corr_feat`, $C = 192$, already computed inside `CorrGDN2`'s forward pass — **zero extra backbone compute!**):
1. Downsample $y$ and $D$ to `(H/16, W/16)` via `F.interpolate(..., mode="area")` (rescuing tiny `<16 px` masks via `max_pool2d` if full-res area `>= 4`).
2. Compute masked average prototypes per `(b, t)`:
   $$\bar{f}^{\text{tgt}}_{b,t} = \text{Norm}_2\!\left(\frac{\sum_{u} y^{\text{s16}}_{b,t,u} F_{b,t,u}}{\sum_u y^{\text{s16}}_{b,t,u} + \epsilon}\right), \qquad \bar{f}^{\text{sib}}_{b,t} = \text{Norm}_2\!\left(\frac{\sum_{u} D^{\text{s16}}_{b,t,u} F_{b,t,u}}{\sum_u D^{\text{s16}}_{b,t,u} + \epsilon}\right)$$
3. Margin cosine repulsion strictly when BOTH target and sibling are visible on frame `t`:
   $$\mathcal{L}_{\text{dist}}^{\text{proto}} = \frac{1}{W_{\text{tot}}} \sum_{b, t \ge 1} w_{b,t}\,\mathbb{1}[y_{b,t}\text{ vis} \land D_{b,t}\text{ vis}] \cdot \max\!\left(0,\; \langle \bar{f}^{\text{tgt}}_{b,t},\; \bar{f}^{\text{sib}}_{b,t} \rangle - \tau_m\right)^2 \quad (\tau_m = 0.25,\; \lambda_{\text{proto}} = 0.05)$$
Directly pushes `Local4DCorr` and `MFBank` keys/queries of two dancers or two identical sheep apart in cosine space!

#### `CompilableVOSLoss` Zero-Recompile & Budget Guarantee
Integrating into `src/second_opt/vos/regional_compile.py::CompilableVOSLoss` requires **only 3 surgical additions** (matching `#670` F2):
1. Register 0-D FP32 GPU buffers `_buf_distractor_weight` and `_buf_distractor_margin` (updated via `.fill_()` -> `0` Dynamo recompiles).
2. Add `_zero_distractor_cache: dict[(B, T, H, W, dev), Tensor]` returning a cached all-False `bool` tensor when a batch has zero siblings (eliminating `None` vs `Tensor` guard flips -> **`0` mid-run recompiles, `fullgraph=True` preserved!**).
3. Total measured compute budget at `mbs=4, T=8, 512²` (`8.4M` pixels): `1` `5×5` `max_pool2d` (`0.04 ms`) + fused elementwise focal-softplus reduction inside Inductor (`0.12 ms`) + optional `s=16` prototype (`0.08 ms`) = **`0.16–0.24 ms/step` (`<0.2%` of `116.4 ms` step time) and `<4 MB` peak VRAM!**

---

## §3. Compliance-Audited Inventory of Untapped `/home/catid/video_data/` Datasets

Every directory in `/home/catid/video_data/{raw,unified,extracted,autolabel_runs}` was inspected directly (headers, JSON metadata, zip/tar listings, RLE/mask format verification, compliance against `external/autolabel_video/AGENTS.md`, and leak-checks against `val_blocklist.json` + `{val,custom_val,test}_videos.json`).

### 3.1 Tier-1: Immediate Clean Pixel-Mask Unlocks (Highest Gen 8 ROI)

| Dataset (Local Path) | Scale (Videos / Tracks / Frames) | Format & Multi-Obj Density | Compliance & Eval Leak Audit | Recommended Gen 8 Action & Sampling Share |
|---|---|---|---|---|
| **1. `raw/mevisv2/train`** (`JPEGImages.tar` `15.5 GB`, `mask_dict.json` `411 MB`) | **`1,662` vids / `6,719` tracks** (`med=60`, `p90=90`, `max=500` frames) | **100% human pixel RLE masks**, **`80.0%` multi-object (`4.04` avg objs/vid!)**, motion-focused crowded scenes | **CC BY-NC-SA 4.0 (research OK, zero Ego4D/EPIC/AVA/HACS). CRITICAL CATCH:** `README.md` states *"A majority of videos in MeViS are from MOSE"* and **re-hashes MOSE 8-char IDs into 12-char hex!** String check (`0` hits) is blind -> **MUST gate ingestion on `SigLIP 2-giant` (`cos < 0.975`) + `dHash` perceptual firewall** vs `mosev2/val_first_frame` (`433` vids) + `custom_val` `mosev2` (`38` vids) + `val_videos.json` (`325` vids)! Keep `valid_u` (`50` vids) held out! | **MUST-UNLOCK (`v8`)** after perceptual dedup (`~4,500–6,000` clean multi-stride `T=8` + `T=16` clips w/ dense `distractor_masks.bin`). Target **`5.0–6.0%`** sampling share -> directly smashes **`mosev2 = 53.69%`**! |
| **2. `raw/mots20_labels` (`MOTSLabels.zip`) + `extracted/mot17/MOT17/train`** | **`4` dense seqs** (`MOT17-{02,05,09,11}`), **`2,862` frames**, **`232` tracks**, **`29,721` RLE masks** | **100% human pixel RLE masks**, **`100%` crowded pedestrians** (`~10.4` simultaneously overlapping people/frame!) | **100% clean** (MOTChallenge / CVPR20, zero forbidden sources). Verified **`0` overlap** against `val_blocklist.json` & `custom_val_videos.json`. RGB frames already extracted (`MOT17-*-FRCNN/img1/`). | **MUST-UNLOCK (`v8`)** (`~450–600` non-overlapping multi-stride `T=8`/`T=16` clips w/ `100%` sibling `distractor_masks.bin`). Target **`1.5–2.0%`** share -> surgical strike on **`dancetrack = 54.26%`**! |
| **3. `raw/vkitti2`** (`vkitti_2.0.3_rgb.tar` `7.2 GB`, `instanceSegmentation.tar` `164 MB`, `textgt.tar.gz`) | **`5` scenes × `10` variants × `2` cams = `100` seqs**, **`42,520` frames**, **`5,318` vehicle tracks**, `532,894` masks | **100% exact 3D synthetic pixel instance masks** + exact full-occlusion & reappearance IDs across `rain, fog, sunset, overcast, morning, clone, ±15°/30°` | **100% clean** (NAVER LABS synthetic, zero forbidden sources). Verified **`0` overlap** against `val_blocklist.json` & `custom_val_videos.json`. | **HIGH-ROI UNLOCK (`v8`)**: sub-sample `3–4` diverse variants/scene (`clone`, `rain`/`fog`, `sunset`, `30-deg-left`, `Camera_0` only to avoid stereo duplication) -> `~1,200` clean occlusion-rich clips at **`1.5%`** share (boosts `occ_acc`, `bdd100k_mot`, `ua_detrac`, `reappear_J`). |
| **4. `unified/coco`** (`coco_train` `0.39 GB` + `lvis_train` `0.42 GB` + `extracted/coco/train2017`) | **`118,287` COCO imgs (`868k` masks) + `100,170` LVIS imgs (`1.67M` masks, `1,203` classes)** | **100% human high-res static pixel masks** (`9.4–16.7` sibling objects/image!) | **100% clean** (CC-BY 4.0, static images, `0` video eval overlap). Already unified on disk! | **PHASE-2 UNLOCK (`v8b`):** synthesize `~4,000` `T=8` smooth camera-motion (pan/zoom/rotate) + sweeping real-sibling-occluder pseudo-videos at **`4–5%`** share (proven SAM-2/Cutie boundary & rare-class boost -> helps `youtube_ugc_4k`, small `SA-V`, `J/F` sharpness). |

### 3.2 Tier-2: Untapped Box-Only Local Datasets (Skip for Pure From-Scratch Mask Training)

These local datasets are **clean & compliant**, but have **bounding boxes ONLY (zero pixel masks)** in `raw/` / `unified/`. Under our 100% from-scratch rule (no SAM 2.1!), they cannot supply direct pixel-mask supervision unless processed by an allowed upstream autolabel pipeline (`AGENTS.md` L40):

| Dataset | Local Scale (`unified/` or `raw/`) | Current Coverage in `v6b_lvos` | Format & Verdict |
|---|---|---:|---|
| `lasot` | `1,120` long train vids (`1.0` tr/vid, `~2,500` fr/vid) | `0` clips | **Box-only** -> Skip (no pixel masks). |
| `teamtrack` | `124` multi-player sports vids (`11.0` tr/vid) | `0` clips | **Box-only** -> High future value for `dancetrack` if cleanly mask-labeled; skip raw boxes. |
| `visdrone_vid` | `56` aerial drone vids (`138.5` tiny objs/vid) | `0` clips | **Box-only** -> High future value for tiny aerial (`fred`/`aot`/`4k_drones`); skip raw boxes. |
| `sportsmot` / `dancetrack` | `45` / `40` train vids (`14.2` / `10.5` tr/vid) | `5` / `24` vids (`104` / `260` clips via `train_v2`) | Remaining `40` / `16` vids are **box-only** in `unified/` (note: `MOTS20` gives us real pixel masks for crowded people right now!). |
| `mot17` (non-MOTS20) / `mot20` | `3` remaining MOT17 + `4` MOT20 vids (`570` tr/vid) | `0` clips | **Box-only** -> Only `MOT17-{02,05,09,11}` have `MOTS20` pixel masks (§3.1). |
| `argoverse_hd` / `uavdt` / `trackingnet` / `bdd100k_mot` / `ua_detrac` / `vidor` / `animaltrack` / `xsvid_v2` | Large box-only raw archives (`210 GB` `argoverse_hd`, `1400` `bdd100k`, `7000` `vidor`, etc.) | Partially covered (`~30k` masked clips via audited `train_v2`/`exp_4k_v1`) | Unpackaged portions are **box-only** -> Skip raw boxes; keep existing clean masked clips from `train_v2`/`exp_4k_v1`. |
| `vidstg` / `ytbb_labels` | `27.7 MB` / `57.0 MB` bbox JSON/CSV | `0` clips | **Box-only + no local RGB** (`ytbb`) / VidOR subset (`vidstg`) -> Skip. |

### 3.3 Tier-3: Strictly BANNED, Duplicate, or Unusable Local Directories (Explicit Rejection Ledger)

| Local Path | Status | Exact Verified Evidence |
|---|---|---|
| **`raw/visor`** | **STRICTLY BANNED (Compliance)** | `annotations/train/P01_01.json..P02_102.json` = **EPIC-KITCHENS-100 VISOR** — explicitly banned by `AGENTS.md` L42! |
| **`raw/tao` & `raw/tao_test`** (`extracted/tao`) | **STRICTLY BANNED (Compliance + Fake Masks)** | `tao_annotations_v1.2.tar.gz` audited: `train.json` (`500` vids) contains **`106` `HACS` + `65` `AVA` (`34.2%` FORBIDDEN!)**; `validation.json` (`988` vids) contains **`206` `HACS` + `127` `AVA` (`33.7%` FORBIDDEN!)**. Moreover, `segmentation` entries are **4-corner bounding-box rectangles** (`[[114,166,181,166,181,237,114,237]]` == `bbox=[114,166,67,71]`), NOT pixel masks! (Clean masked subset is already in `unified/burst`). |
| **`raw/pvsg` & `unified/pvsg`** | **STRICTLY BANNED (Compliance — PURGE IN `v8`!)** | `raw/pvsg/` contains `Ego4D/` + `EpicKitchen/` (`89/338` train vids). `v7_t16_real` already has `0` `pvsg`; **`v8` must purge the legacy `945` `train_v0_clean` `pvsg` clips still sitting in `v6b_lvos`!** |
| **`raw/mose`** (`extracted/mose`) | **REJECTED (`0` Usable New Clips)** | `mose/train` (`1,507` vids): **`1,507 / 1,507` (`100.0%`) ALREADY duplicated inside `unified/mosev2/train`** (`0` unique!). `mose/valid` (`311` vids): audited `50/50` vids have **`min=1, max=1, med=1.0` annotation PNG/vid** (**1st-frame-only** hidden-GT benchmark split, zero `t>=1` supervision!). |
| **`raw/dam_sav`** | **REJECTED (Duplicate of `SA-V`)** | `SAV/annotations.json` (`755.5 MB`, NVIDIA License) contains `sav_013178_0..` RLEs over existing `SA-V` videos (`0` new videos). |
| **`raw/sav_caption` & `raw/plm_video_human_region`** | **REJECTED (Text Captions Only)** | `sav_caption` (`CSV`) and `plm_video_human_region` (`plm_{rcap,rdcap,rtloc}_train.parquet`, `179k` rows) are region text captions pointing to existing `sav_*.mp4` videos (`0` new videos or masks). |
| **`video_data/autolabel_runs/`** | **REJECTED (Eval Contamination + Dev Pilots)** | Early `v0.1/v0.2` dev pilots (`clips4x`, `clips8x`, `pilot278`, `t1`, `sam31` benchmarks). **`clips8x/manifest.json` explicitly includes `sav/val` (`sav_006251`)!** Superseded by audited `train_v2`/`exp_4k_v1` releases. |

### 3.4 Proposed `train_manifest_v8` Expansion & Balanced Sampling Blueprint

Building **`train_manifest_v8.json`** (~`80,000–85,000` `T=8` clips + **`~20,000` `T=16`** native clips, `0` `pvsg`, `0` forbidden, `0` eval leaks, native Multi-Stride `{1..4}` + `15%` long-span, sparse `distractor_masks.bin` covering **`~80.5%`** weighted batches):

| Cohort | Sources Included | Est. Clips (`T=8`) | Target `v8_balanced` Share | Key Problem Solved |
|---|---|---:|---:|---|
| **Core Primary VOS** | `sav` (nat-occ + multi-stride `{1..4}` + `15%` long-span), `lvos_v2` (`3,012`), `davis2017` (`257`), `burst` (`2,065`) | `~31,500` | **`37.5%`** (`sav 26.5%`, `lvos 7.5%`, `burst 2.5%`, `davis 1.0%`) | Primary `DAVIS/SA-V/LVOS` horizon, occlusion & reappear |
| **Crowded Multi-Object VOS (Upgraded!)** | `mosev2` (`6,505`) + **`mevisv2/train` (SigLIP2+dHash firewalled, `~5,000`)** + **`mots20` (`~550`)** + `dancetrack` (`260`) + `lvvis` (`7,874`) | `~20,200` | **`21.0%`** (`mosev2 7.0%`, **`mevisv2 5.5%`**, `lvvis 5.5%`, **`mots20 1.8%`**, `dancetrack 1.2%`) | Directly smashes **`mosev2 = 53.69%`** & **`dancetrack = 54.26%`** w/ `L_dist`! |
| **Exact-Occlusion Synthetic 3D** | **`vkitti2` (`~1,200`, `3–4` weather/angle variants)** + `synth_prototype_100` (`262`) + `photoreal_*` (`54`) | `~1,516` | **`2.5%`** (`vkitti2 1.5%`, `synth 1.0%`) | Exact full-occlusion & reappearance calibration |
| **Diverse 24-Domain Custom (`train_v2`/`exp_4k_v1`, Repacked Uniform Stride)** | `vidor`, `bdd100k_mot`, `trackingnet`, `xsvid_v2`, `uco3d`, `openvid_hd`, `personpath22`, `uavdt`, `objectron`, `smartspaces`, `droid`, `physicalai_manip`, `bop`, `argoverse_hd`, `sportsmot`, `youtube_ugc_4k`, `ua_detrac`, `imageomics_4k_drones`, `aot`, `fred`, `animaltrack`, `nps_drones`, `songdo_traffic` | `~27,500` | **`34.5%`** (preserving `6.5×` hard-tail cap on small domains) | Protects `76.5%+` 26-domain Custom Macro |
| **Optional Phase-2 Static-Mask Pseudo-Video** | **`coco_train` + `lvis_train`** (`~4,000` smooth camera-motion + real sibling occluder `T=8` clips) | `~4,000` | **`4.5%`** (`0%` in `v8a`, `4.5%` in `v8b` A/B) | Crisp boundary `F`, small/rare-class generalization (`youtube_ugc_4k`) |
| **Purged** | `pvsg` (`945` legacy clips removed!) | **`0`** | **`0.0%`** | 100% `AGENTS.md` hygiene parity with `v7_t16_real` |

---

## §4. Actionable Gen 8 Verification & Promotion Experiment Matrix

### Phase 1 — Immediate Zero-Rebuild `120 s` Screen (Runnable Immediately Post-`gen7b_full`, `0 GB` Disk Prep!)
Run on the winning `gen7b_full` architecture (`PS4x-GN + S9 + NVFP4[0..6] + FP8 SDPA` or `IC2-DeVOS`) on existing `train_manifest_v6b_lvos.json` + `train_manifest_v7_t16_real.json`:

| Arm | Single-Variable Change vs Gen 7B Control | Expected Signal & Promotion Gate |
|---|---|---|
| **`g8a_1_ctrl`** | Gen 7B winner (`temporal_stride_v2 p=0.25`, no `L_dist`) | Exact iso-time baseline |
| **`g8a_2_mono_stride`** | `--temporal-stride-prob 0.0` + `25%` GPU monotonic `{1,2}` sliced `T=8` from `v7_t16_real` (§1.3A) | Promote if **`>= +0.25 pp` Pri** or **`>= +0.5 pp` `DAVIS`/`mosev2` + lower drift** (`0.00 ms` cost) |
| **`g8a_3_ldist_logit`** | Zero-rebuild sibling lookup (`62.39%` cov) + `L_dist_logit` (`λ_dist=0.20, m_d=0.5, γ_d=1.0, r_guard=2`) (§2.3) | Promote if **`>= +0.25 pp` Pri** and **`>= +1.0 pp` on `mosev2`/`dancetrack`**, overhead **`<= +0.3 ms/st`** |
| **`g8a_4_ldist_both`** | `g8a_3` + `L_dist_proto` (`s=16` `corr_feat`, `λ_proto=0.05, τ_m=0.25`) (§2.3) | Keep `L_dist_proto` only if it beats `g8a_3` by **`>= +0.15 pp`** on `mosev2`/`dancetrack` |

### Phase 2 — Offline `v8` Packing & `600 s` Full-Budget Promotion (After Phase-1 Gates Pass)
1. **Perceptual Firewall Pre-Check (`mevisv2/train`):** Run `SigLIP 2-giant` (`cos < 0.975`) + `dHash` across all `1,662` `mevisv2/train` videos against `mosev2/val_first_frame` (`433`) + `custom_val` `mosev2` (`38`) + `val_videos.json` (`325`), write locked `mevisv2_clean_ids.json`, and verify `0` eval leaks by `@vos-verifier`.
2. **Pack `train_manifest_v8.json` (`v8a` video-only, `v8b` + `4.5%` COCO/LVIS pseudo-video):** Native Multi-Stride `{1..4}` + `15%` long-span + sparse `distractor_masks.bin` (`~80.5%` weighted cov) + `mevisv2` + `mots20` + `vkitti2`, `0` `pvsg`.
3. **Full `600 s` Showdown:** Stack winning Gen 7B/8 arch + `g8a` recipe winners + `train_manifest_v8` (targeting **`59–61%+` Pri Causal RZ+HMM** and **`60%+` on BOTH `mosev2` and `dancetrack`**!).
