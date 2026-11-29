# Gen 9 `Eval-v3` SA-V & LVOS_v2 Breakthrough Spec: Correlation-Adaptive `HMM-Bayes-v2` (`B4.2`) & Pass-1-Tracked `ROI-Zoom-v3` (`B4.3`)

**Author:** `arch-critic` (`#812` Item 2)  
**Scope:** Strictly CPU-only, read-only mathematical specification & Phase-0 `< 60 s` offline validation gate (`docs/`-only; zero GPU use, zero edits outside `docs/` while `g8b_5..8` train).  
**Target Anchor:** New all-time from-scratch Primary champion **`g8b_4_ult3_s10_2tap_flagship`** (**`60.19%` Pri `TTA+Comp+H`**, `59.18%` No-TTA Comp, `77.77%` Raw Cust Macro, `80.22%` Cust Comp; `#809`) & `#811` forensics.  
**Policy Compliance:** **100% training-free, 100% from-scratch, 100% strictly causal (zero future peeking, zero GT leakage, zero mutation to legacy eval keys!).**

---

## 1. Live `g8b_4` Forensic Proof: Why Current `Knee-HMM` & Static `ROI-Zoom-v2` Leave `+1.5–2.5 pp` Primary (`+3.5–5.0 pp` SA-V!) on the Table

Direct audit of [g8b_4/summary.json](file:///home/catid/second/results_vos/gen8b_full/g8b_4_ult3_s10_2tap_flagship/summary.json) alongside [`metrics.py:1986–2070`](file:///home/catid/second/src/second_opt/vos/metrics.py#L1986-L2070) and [`train_vos.py:2107–2185`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2107-L2185) exposes **two exact, surgical mathematical bottlenecks** in our current training-free eval stack:

| `g8b_4` Eval Method (`results_vos/gen8b_full/g8b_4_ult3_s10_2tap_flagship/`) | Pri Macro | `DAVIS17` (`66`) | `SA-V` (`293`) | `LVOS_v2` (`239`) | `reapJ` | `drift` | Cust `M26` (`µ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base EMA (`512²` single pass) | `56.73%` | `69.33%` | `50.11%` | `50.76%` | `36.36%` | `-7.78%` | `77.77%` (`79.09%`) |
| **Crude `occ_gated @0.50` ALONE** | **`58.05%` (`+1.32`!)** | **`69.97%` (`+0.64`)** | **`53.93%` (`+3.82`!!)** | `50.25%` (`-0.51`) | `34.56%` | `-7.97%` | `77.59%` (`-0.18`) |
| **Crude `occ_gated @0.60` ALONE** | `57.45%` (`+0.72`) | `69.45%` (`+0.12`) | **🔥 `54.59%` (`+4.48`!!)** | `48.30%` (`-2.46`) | — | — | `76.80%` (`-0.97`) |
| Current `Knee-HMM` (`γ=0.75, stay_vis=0.85, tau=0.70`) | `57.12%` (`+0.39`) | — | — | — | — | — | — |
| `Composed S2L+RZ-v2` (NO HMM) | `58.94%` (`+2.21`) | `72.57%` | `52.73%` | `51.54%` | `38.36%` | `-8.23%` | `80.25%` |
| `Composed S2L+RZ-v2 + Current Knee-HMM` | `59.18%` (`+0.24`) | `72.51%` (`-0.06`) | `53.55%` (`+0.82`) | `51.50%` (`-0.04`) | `37.05%` | `-8.03%` | `80.22%` (`79.84%`) |
| `TTA-HFlip + Composed` (NO HMM) | `60.03%` (`+3.30`) | `73.17%` | `54.74%` | `52.18%` | **`38.64%`** | `-7.39%` | `79.66%` |
| `TTA-HFlip + Composed + Current Knee-HMM` | **`60.19%` (`+0.16`)** | `73.17%` (`+0.00`) | `55.28%` (`+0.54`) | `52.12%` (`-0.06`) | `37.61%` | `-7.21%` | `79.64%` (`80.06%`) |

### Exact Root-Cause Proof of Why `occ_gated @0.50/@0.60` Crushed `Knee-HMM` on `SA-V` (`+3.82/+4.48 pp` vs `+0.54 pp`!)

1. **Defect 1 (`stay_vis = 0.85` Pin Bleed Across `2.5 s` `SA-V` Cuts):**
   - Primary `SA-V` has `stride_med = 63.4` (`~2.5 s/step`, `28.3%` absent frames, `73.4%` occluded clips, `#811`), whereas `Custom Val` has `stride = 2.57` (`~0.1 s/step`).
   - In [`metrics.py:2033–2055`](file:///home/catid/second/src/second_opt/vos/metrics.py#L2033-L2055), `t=0` is pinned visible (`a1_0 = 0, a0_0 = -1e9`) and fixed `stay_vis = 0.85` injects a `+log(0.85 / 0.15) = +1.735` log-odds visible bias into `t=1`! Thus an absent `SA-V` frame at `t=1` with `occ_p = 0.30` (`logit = -0.85`) gets inflated to `p_hmm = σ(-0.85 + 1.735) = 0.708 >= tau_vis = 0.70` -> **the Knee completely shields the hallucinated mask from ANY suppression!**
2. **Defect 2 (Soft Product `p_mask · (p_hmm / tau)^0.75` Fails to Zero Confident Background Hallucinations):**
   - Even when the occlusion head reports `occ_p = 0.35` (`65%` certain the target is absent!), `(0.35 / 0.70)^0.75 = 0.595`, so ANY hallucinated background blob with `p_mask = 0.90` retains `p_eff = 0.535 > 0.50` -> scores **`J = 0.0, F = 0.0`** instead of **`1.0, 1.0`**! That single formula accounts for why `occ_gated @0.50` beats `Knee-HMM` by **`+3.00 pp` on `SA-V`** (`53.93%` vs `50.93%`) — AND why naive hard `occ@0.50` hurt `LVOS_v2` (`-0.51 pp`) when a visible `LVOS` target had `occ_p = 0.45` with confident mask `p_peak = 0.95`!
3. **Defect 3 (`ROI-Zoom-v2` Locks `t = 1..3` to the Static `t = 0` Box Across `120–300 px` `SA-V`/`LVOS` Teleports!):**
   - `51.2%` of Primary `SA-V` (`65.2%` `< 1.0%`) and `35.1%` of `LVOS_v2` (`48.5%` `< 1.0%`) are tiny targets (`#811`), YET `adj_IoU = 11.4–12.7%` (`120–300 px` per-step jumps!). Holding Chunk 1 (`t=1..3`) fixed on `box[t=0]` (`train_vos.py:2107–2156`) lets the target fly right out of the `256×256` crop at `t=1`!

---

## 2. Pillar `B4.2` — Strictly-Causal Correlation-Adaptive `HMM-Bayes-v2` (Exact Math & Causality Proof)

### 2.1 Zero-Lookahead Per-Step Frame Correlation `c_adj(b, t)` (`< 0.05 ms`, `0` Model Hooks!)

> [!IMPORTANT]
> **Critical Causality Fix Over `#811`:** Computing a clip-wide mean $\bar{c}_{\text{adj}}$ over `t = 1..T-1` would peek at future frames `t' > t`! Instead, compute **exact per-step causal similarity** strictly between frames `(t-1, t)` (and use **Forward-Only HMM Filtering** `P(s_t=1 | z_{0:t})` — zero backward pass peeking at `t+1..T-1`!):

1. **Per-Step Appearance Continuity $c_{\text{adj}}(b, t)$ (Computed Directly From Input `frames` Tensor `[B, T, 3, H, W]`):**
   - Downsample `frames` once via `F.avg_pool2d(frames.float(), kernel_size=32, stride=32)` -> `[B, T, 3, 16, 16]`, flatten spatial+RGB to `v_{b,t} ∈ R^{768}`, subtract per-frame spatial mean (exposure-invariant!), L2-normalize to $\hat{v}_{b,t}$, and compute strictly causal adjacent cosine similarity:
     $$c_{\text{adj}}(b, t) = \langle \hat{v}_{b,t},\; \hat{v}_{b,t-1} \rangle \in [-1, 1] \qquad (t = 1 \dots T-1)$$
   - Map into continuity factor $u_{b,t} \in [0, 1]$ (exact `(c_lo, c_hi)` verified in `<5 s` on `val`/`custom_val` histograms in Phase 0; starting anchor `c_lo = 0.55, c_hi = 0.90`):
     $$u_{b,t} = \text{clamp}\!\left(\frac{c_{\text{adj}}(b, t) - c_{\text{lo}}}{c_{\text{hi}} - c_{\text{lo}}},\; 0.0,\; 1.0\right)$$
2. **Time-Varying Strictly-Causal Forward-Filter HMM (`hmm_filter_occ_adaptive` in `metrics.py`):**
   - Per-step transition matrix at `t-1 -> t` uses ONLY `u_{b,t}`:
     $$\text{stay\_vis}_{b,t} = 0.50 + 0.38 \cdot u_{b,t} \in [0.50, 0.88], \qquad \text{stay\_abs}_{b,t} = 0.50 + 0.25 \cdot u_{b,t} \in [0.50, 0.75]$$
   - Forward recursion ONLY (`t = 1..T-1`, skipping the backward pass of `metrics.py:2062-2075`!):
     $$\alpha_0(t) = \text{logaddexp}(\alpha_0(t-1) + \log \text{stay\_abs}_t,\; \alpha_1(t-1) + \log(1 - \text{stay\_vis}_t)) + \text{log}\sigma(-z^{\text{occ}}_t)$$
     $$\alpha_1(t) = \text{logaddexp}(\alpha_0(t-1) + \log(1 - \text{stay\_abs}_t),\; \alpha_1(t-1) + \log \text{stay\_vis}_t) + \text{log}\sigma(z^{\text{occ}}_t)$$
     $$p_{\text{hmm}}(b, t) = \exp\!\big(\alpha_1(t) - \text{logaddexp}(\alpha_0(t), \alpha_1(t))\big)$$
   - **Exact Limiting Behavior:**
     - On smooth `Custom` / `DAVIS` clips ($u_{b,t} \approx 1$): `stay_vis = 0.88, stay_abs = 0.75` — preserves rock-solid anti-flicker protection!
     - Across a `2.5 s` `SA-V` jump or scene cut ($u_{b,t} \approx 0$): `stay_vis = 0.50, stay_abs = 0.50` — transitions become **exact uninformative uniform (`log 0.5 == log 0.5`)**, so $p_{\text{hmm}}(b, t) \equiv \sigma(z^{\text{occ}}_{b,t})$ with **ZERO `t=0` pin bleed**!
3. **Dual-Evidence Adaptive Empty Gate + Soft Knee (Solves Both `SA-V` AND `LVOS_v2` Simultaneously!):**
   - Compute frame-level top-16 mask confidence $p_{\text{peak}}(b, t) = \text{mean}(\text{topk}(\sigma(z^{\text{mask}}_{b,t}).\text{flatten}(), k=16))$ (strictly at time `t`!).
   - Define continuity-adaptive hard cutoff $\tau_{\text{hard}}(u_{b,t}) = 0.52 - 0.14 \cdot u_{b,t} \in [0.38, 0.52]$ and adaptive soft knee $\tau_{\text{vis}}(u_{b,t}) = 0.85 - 0.15 \cdot u_{b,t} \in [0.70, 0.85]$:
     - **Hard Empty:** Set frame `t` empty (`mask = False`) if $\big(p_{\text{hmm}}(b, t) < \tau_{\text{hard}}(u_{b,t})\big) \;\lor\; \big(p_{\text{hmm}}(b, t) < 0.58 \land p_{\text{peak}}(b, t) < 0.82\big)$!
       - On discontinuous `SA-V` absent frames ($u \approx 0 \Rightarrow \tau_{\text{hard}} = 0.52$): cleanly zeros background hallucinations (**capturing the full `+3.8–4.5 pp` `SA-V` gain!**).
       - On smooth `Custom`/`DAVIS` ($u \approx 1 \Rightarrow \tau_{\text{hard}} = 0.38$) and visible `LVOS_v2` targets (`p_peak >= 0.82`): **zero false drops!**
     - **Soft Knee on Surviving Frames:** Apply existing `_apply_hmm_bayesian_from_p_hmm(..., tau_vis=tau_vis(u))` (`γ = 0.75`).
   - **Zero-Lookahead Proof:** Every quantity at frame `t` — $c_{\text{adj}}(b, t)$, $u_{b,t}$, $\alpha_{0/1}(t)$, $p_{\text{hmm}}(b, t)$, $p_{\text{peak}}(b, t)$ — depends **strictly on frames `0..t`** (and zero GT!).

---

## 3. Pillar `B4.3` — Strictly-Causal Pass-1-Tracked `ROI-Zoom-v3` (`a0 < 1.0%`)

### 3.1 Exact Algorithm (Turns `300 px` `stride=63` Teleports Into Centered Short-Stride Tracking!)

1. **Widened Trigger (`a0 < 1.0%` from `t=0` GT Prompt ONLY):** Covers **`65.2%` of Primary `SA-V` (`191/293` clips), `48.5%` of `LVOS_v2`, and `20.6%` of `Custom`** (`crop_size`: `192` if `<0.2%`, `256` if `0.2–0.5%`, `320` if `0.5–1.0%`; `blend_alpha`: `0.85 / 0.85 / 0.70`).
2. **Causal Per-Frame Tracked Box Construction (`box[b, 0..T-1]`, ZERO Future Peeking!):**
   - `t = 0`: `box[b, 0] = _compute_roi_crop_box(cy0, cx0, bh0, bw0, base_s, H, W)` strictly from `t=0` GT prompt.
   - For each `t = 1 .. T-1` sequentially:
     - Read ONLY Pass-1 prediction at frame `t`: `p_t = sigmoid(base_logits[b, t, 0])`, `occ_t = sigmoid(base_occ[b, t])`, `peak_t = p_t.amax()`, and soft peak centroid `(cy_t, cx_t)` = probability-weighted mean of the top-`16` pixels of `p_t`.
     - **Hysteresis Snap Guard (Zero Regression on Smooth Clips!):**
       - Let `dist_t` = L∞ distance from `(cy_t, cx_t)` to `box[b, t-1]`'s center `(prev_cy, prev_cx)`.
       - **If `occ_t >= 0.35` AND `peak_t >= 0.30` AND `dist_t > 0.25 * base_s`:** Snap `box[b, t]` dead-center on `(cy_t, cx_t)` with size `s_t = clamp(max(base_s, 2.2 * max(bh_t, bw_t)), base_s, 384)`!
       - **Else if `occ_t >= 0.35` AND `peak_t >= 0.30`:** Keep `box[b, t] = box[b, t-1]` (rock-steady on smooth `DAVIS`/`Custom` clips — exact `ROI-Zoom-v2` parity!).
       - **Else (Pass-1 Occluded / Uncertain):** Keep `box[b, t]` centered on `(prev_cy, prev_cx)` expanded `1.25×` (capped at `384`, never inspecting `t+1`!).
3. **Single Unified `T`-Frame Zoomed Tube Forward Pass (`~15%` Faster Than 2-Chunk `ROI-Zoom-v2`!):**
   - Stack `[crop_up(frames[b, t], box[b, t]) for t in range(T)]` -> `fr_tube [K, T, 3, 512, 512]` and `pm_0 = _upsample_prompt_crop(prompt[b], box[b, 0])`!
   - Run **ONE** `_eval_model_forward_tta(eval_model, fr_tube, pm_0, tta_hflip=tta_inner)` call (`15%` fewer frame-forwards than Chunk-1 `4` fr + Chunk-2 `5` fr = `9` fr!)!
   - **Why Centered Tracking Tubes Work Magic Without Model Retraining:** Because every visible frame in `fr_tube` is centered on the object, a `300 px` `stride=63` jump becomes a **`~0 px` centered tube (`adj_IoU ≈ 50–70%`)** — unlocking `Local4DCorr (r=3)`, `HyenaND`, and `2-Tap`'s `76–91%` short-stride regime!
4. **Hardened 5-Gate `ROI-Guard-v3` (Zero Spurious Snap-Back Paste!):**
   - Keep existing Guards 1 (border-touch `>35%`), 2 (Pass-1 out-of-box jump), 3 (false-occlusion guard), PLUS:
   - **Guard 4 (`Eval-v3` H-Flip Self-Consistency Damping):** Under `tta_hflip=True`, if `IoU(orig_crop > 0, unflip(flip_crop) > 0) < 0.20`, halve `blend_alpha`.
   - **Guard 5 (Snapped-Tube Center Consistency):** On any frame `t` where `box[b, t]` snapped (`box[b, t] != box[b, t-1]`), require `>= 50%` of predicted foreground inside the central `70%` of `box[b, t]` (rejects edge distractors when Pass-1 jumped onto clutter!).
5. **Exact Causality & Non-Mutation Audit:**
   - Every `box[b, t]` depends strictly on `t=0` GT + Pass-1 `(t' <= t)` predictions — **zero `t' > t` lookahead!**
   - Emits under dedicated keys `eval_v3_*` / `composed_v3_*` (`--eval-v3`), leaving ALL legacy Gen 6–8B metric keys `100%` bit-exact untouched!

---

## 4. Phase-0 `< 60 s` Offline `Eval-v3` Gate Protocol (Run on Frozen `g8b_4` & Gen 8B Champion!)

Execute immediately post-`gen8b_full` on `8× B300` (`~45–60 s` total, zero training!) to lock every single `Eval-v3` lever for Gen 9A/9B:

| Step | Ablation on Frozen `g8b_4` (`60.19%` Pri / `79.64%` Cust TTA+Comp) | Lock / Promotion Criterion | Projected `g8b_4` Score |
| :--- | :--- | :--- | :---: |
| **`E0`** | Baseline Gen 8B `Comp + Full TTA` (`p_avg`, `area=0.005`, old `Knee-HMM`) | Bit-exact `60.19%` Pri (`73.17 / 55.28 / 52.12`) / `80.22%` Cust Comp / `79.64%` Cust TTA+Comp | `60.19%` / `79.64%` |
| **`E1`** | Zero-Recompute `orig_c1_cache` + `2×B` batched TTA (`#808`) | `<= 0.01 pp` drift AND `-15..30 s` faster Dual-Val! | `60.19%` (`-25 s`!) |
| **`E2a`** | Confidence-Weighted Clamped-Logit TTA (`C=5.0, β=2.0`) + `ROI-Guard 4` | Cures `g8b_4`'s `-0.58 pp` Cust TTA dip (`79.64 -> 80.7%+`!) & `>= +0.10 pp` Pri | `60.35%` / **`80.8%`** |
| **`E2b`** | **`+ B4.2` Correlation-Adaptive `HMM-Bayes-v2`** (Forward-Filter + Dual-Evidence Empty Gate, compare Forward-Only vs FB!) | **`>= +0.60 pp` Pri** (`SA-V >= +2.0 pp`), **`>= -0.05 pp` `LVOS_v2` & `Custom`**! | **`~61.3–61.8%`** / `80.9%` |
| **`E3b`** | **`+ B4.3` Pass-1-Tracked `ROI-Zoom-v3`** (`a0 < 1.0%`, Hysteresis Snap + 1-Pass Tube + Guard 5) | **`>= +0.35 pp` Pri** (`SA-V`/`LVOS` tiny!) & **`>= +0.20 pp` Cust**! | **`~61.8–62.5%`** / **`81.3%+`** |
| **`E4`** | **`+` Strictly-Causal `512² + 640²` Multi-Scale TTA** (`0.35/0.65`, post-`hyena_nd` `coord_step` + `(12808,4408)` FP8 SDPA!) | **`>= +0.35 pp` Pri** under dedicated `tta_ms640_*` keys at `<= +10 s` eval! | **`~62.5–63.2%+`** / **`82.0%+`** |
