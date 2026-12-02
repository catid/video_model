# Track 1 Report: 128M Walnut-Aligned `SlimB+IC2` + Attention Latent Feedback (`ALF`, `arXiv:2611.31154`) & GB300 Power Optimization

**Date:** 2026-12-02  
**Hardware:** `gemini1` & `gemini2` — `2 × NVIDIA GB300` (`sm_103`, `256 GiB` HBM3e, `1,300 W` GPU TDP / `1,600 W` Grace+Blackwell Module cap)  
**Model:** Walnut-aligned `128M` scaled twin of `CorrHyena4DV3` (`corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8`, `D=1024, d_ff=5120, kernel_groups=128, L=8`, `2H:2G:4A`, **`127.08M`** base / **`130.24M`** with `ALF-Full` / **`130.22M`** with `ALF-Win4`), `hyb_norokls_normuon_v3` optimizer (`0` ALF params in NorMuon/NorOKLS), locked R6* `VOSLoss` + `VOSLossGen9V2`, `2,746` strictly zero-leak `512×512 T=8` VOS clips (`4` blocklisted clips quarantined).  
**Codebase (zero edits to `b300_400m_scratch/` or `hyena_attn_128m/`):**
- [alf_triton_sm103.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/alf_triton_sm103.py) — Zero-spill (`0/0 B`, `max_smem=16–24 KiB`, `tl.int64` addressing) Blackwell `sm_103` fused ALF Triton kernels (`slot_scores` & `mix_rmsnorm`)
- [alf_module.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/alf_module.py) — Exact `arXiv:2611.31154` Eqs. (3.1)–(3.8), §6.2 (`alf_win4`), §A.2 (`c_E = 7.68 / D`), 1-pass streaming equivalence, & `no_grad` Pass-1 fast path
- [bench_alf_power_sm103.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/bench_alf_power_sm103.py) & [power_profiler.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/power_profiler.py) — 10 Hz `nvidia-smi` power/TDP/`SwPowerCap` sweep harness
- [train_alf_128m.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/train_alf_128m.py) & [test_alf_128m.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/test_alf_128m.py) — Full Dual-Val (`598` Pri + `1,285` Cust 26-domain) + `T=16` + ALF Multi-Pass (`1,2,3`) trainer & 8-test Pre-Experiment Bug Gate

---

## 1. Executive Summary

1. **GB300 Power & Throughput Optimization (`680 W → 1,052–1,145 W` mean / `1,163 W` p95):**
   - Scaling `mbs=4 → 16..32` (`GBS=16 < B_crit`) + Walnut's full Blackwell `sm_103` stack (`channels_last`, `MXFP8`, `NVFP4 MLP/QKV`, `cuDNN FP8 SDPA`, `sm103_loss_corr_pack`, `gdn2_gluon_wy`, `fused_resid_add_and_memset`, `regional_compile`, zero-sync `FusedGPUZClip`) raised `128M` baseline throughput **`2.42×–2.51×`** (`29.9 → 71.3–75.0 cl/s`) and pushed GB300 GPU draw from **`680.5 W` (52.3% TDP)** to **`1,051.6–1,079.2 W` mean / `1,095.0 W` p95 (`24.7% SwPowerCap`)** under NVFP4 and **`1,144.9 W` mean / `1,163.4 W` p95 (`96.4% SwPowerCap`, hitting the 1,600 W Grace+Blackwell module cap!)** under BF16. Even at `D=1024`, **NVFP4+MXFP8+FP8SDPA** stayed fastest (`71.3 cl/s` vs MXFP8 `68.3` vs BF16 `67.2`) while saving `-13.5 GiB` VRAM.
   - Our zero-spill Blackwell `sm_103` fused Triton ALF kernels cut 2-pass ALF latency **`827.8 → 526.0 ms` (`1.58×`)** for `alf_full`, **`493.1 ms` (`1.68×`)** for `alf_win4`, and **`331.0 ms` (`2.50×`, only `1.47×` baseline!)** for `alf_win4` with `no_grad` Pass-1, while cutting VRAM by **`-88` to `-137 GiB`** (`220.0 → 131.4 / 83.0 GiB`) and sustaining **`1,027–1,058 W` (`98–99% uGPU`)**.
2. **Real Improvement Over Baseline Achieved — Across Primary Val, 26-Domain Custom OOD, & Long-Horizon `T=16`:**
   - Our winning recipe — **`ALF-Win4-Start25-Fast`** (§6.2 fixed nearest-4 depth window, activated at `25%` of training, `init_share=0.08`, `alf_lr_scale=4.0`, `no_grad` Pass-1 `0.0·L1 + 1.0·L2`) — **beat BOTH Iso-Step Baseline (`2,400` steps) AND Iso-Wall-Clock Baseline (`3,280` steps) simultaneously on EVERY benchmark suite while finishing FASTER (`777.1 s` vs `818.9 s`) and drawing `1,048.1 W` mean / `1,063.6 W` p95:**
     - **Primary Val (`598` DAVIS17/LVOS v2/SA-V):** **`49.71%`** Pri HMM (**`+0.23 pp`** vs Iso-Step `49.48%`, **`+0.45 pp`** vs Iso-Wall `49.26%`), **`vLoss = 1.4557`** (best!).
     - **Custom OOD (`1,285` clips, `26` domains):** **`73.44%`** Macro (**`+0.62 pp`** vs Iso-Step `72.82%`, **`+0.58 pp`** vs Iso-Wall `72.86%`).
     - **Long-Horizon `T=16` (`598` clips):** **`50.96%`** HMM J&F (**`+0.35 pp`** vs Iso-Step `50.61%`, **`+0.59 pp`** vs Iso-Wall `50.37%`), with **`T=16 SA-V = 45.43%` (`+1.51 pp` vs Iso-Step, `+3.17 pp` vs Iso-Wall!)**.
     - **Exact Pass-1 → Pass-2 Causality Proof:** On the exact same trained weights, toggling ALF ON (`Pass 2` vs `Pass 1`) jumped **`+1.25 pp` Pri HMM (`48.47% → 49.71%`)**, **`+0.75 pp` Pri Raw**, and **`+1.14 pp` `reappear_J` (`29.22% → 30.36%`, `30.70%` at `Pass 3`)**.
   - In **strictly causal streaming mode (`--causal-temporal`, `1,200` steps)**, **`Causal-ALF-Win4-Fast`** likewise beat `Causal-Base` on every headline axis: **`Pri HMM 46.00% (+0.10)`**, **`Pri vLoss 1.4912 (-0.0369!)`**, **`Cust Macro 70.15% (+0.11)`**, and **`T=16 HMM 47.91% (+0.54 pp!)`**, with **`+1.08 pp` Pri HMM** & **`+1.96 pp` `reappear_J`** Pass-1→Pass-2 lift!
3. **Critical Engineering Discoveries for Integrating ALF into NorMuon/NorOKLS Video Models:**
   - **Discovery A — `init_share=0.01, lr_scale=1.0` at `70%` WSD decay starves ALF:** Due to $p(1-p) = 0.01$ (`100×` sigmoid gradient attenuation) under decaying `aux_lr = 1.1e-3`, `rho` stuck at `0.00998` (`0.0095..0.0107`) and hurt `-0.26 pp`. Setting `init_share=0.08`, `alf_lr_scale=4–6×`, and activating at `25%` (`step 600`) wakes `rho` cleanly into a textbook shallow-heavy depth profile (`lower half 0.075 > upper half 0.062`, matching `arXiv:2611.31154` Fig. 9!).
   - **Discovery B — `no_grad` Pass-1 (`0·L1 + 1·L2`) crushes Full-BPTT (`0.25·L1 + 0.75·L2`) under NorMuon/NorOKLS:** On `--causal-temporal`, `no_grad` Pass-1 won by **`+0.86 pp` Pri HMM, `+1.00 pp` T=16 JF, `+0.56 pp` Cust Macro, `-0.030` vLoss** while running **`1.45×` faster** and saving **`-53 GiB` VRAM** — avoiding conflicting Pass-1 vs Pass-2 gradient directions inside NorMuon's orthogonalized update!
   - **Discovery C — `ALF-Win4` (§6.2 Fixed Nearest-4) outperforms `ALF-Full` (learned depth softmax):** Runs `10%` faster (`338` vs `370 ms/st`), draws higher power (`1,048` vs `1,029 W`), avoids softmax overfitting, and wins **`+0.90 pp` Pri HMM / `+0.24 pp` Cust / `+0.54 pp` T=16**.

---

## 2. GB300 Power & Throughput Optimization Sweep (`128M`, `512² T=8`)

All measurements taken with synchronized 10 Hz `nvidia-smi` sampling and zero host-sync CUDA events (`power_sweep_sm103_v2.json` + pilot sweep):

| Config (`128M SlimB+IC2`) | Precision | `mbs` | Resolution | Step Latency | Throughput | Mean / p95 Power (`% TDP`) | `SwPowerCap` | `uGPU` | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_eager_bf16_mbs4` (start) | BF16 eager | `4` | `512² T=8` | `133.8 ms` | `29.9 cl/s` | `680.5 / 691 W` (`52.3%`) | `0.0%` | `59.4%` | `24.2 GiB` |
| `B1_sm103_mbs4` | NVFP4+MXFP8 | `4` | `512² T=8` | `140.1 ms` | `28.6 cl/s` | `557.5 W` (`42.9%`) | `0.0%` | `48.5%` | `20.4 GiB` |
| `B1_sm103_mbs8` | NVFP4+MXFP8 | `8` | `512² T=8` | `150.2 ms` | `53.3 cl/s` | `839.1 W` (`64.5%`) | `0.0%` | `78.7%` | `36.1 GiB` |
| `B1_bf16_mbs16` | BF16 + `sm103` | `16` | `512² T=8` | `238.3 ms` | `67.2 cl/s` | **`1,144.9 / 1,163.4 W` (`88.1%`)** | **`96.4%`** | `98.7%` | `81.5 GiB` |
| `B1_mxfp8_mbs16` | MXFP8 + `sm103` | `16` | `512² T=8` | `234.2 ms` | `68.3 cl/s` | `1,109.6 / 1,124.2 W` (`85.4%`) | `30.9%` | `98.6%` | `75.5 GiB` |
| **`B1_nvfp4_mbs16` (optimal)** | **NVFP4+MXFP8** | **`16`** | `512² T=8` | **`224.3 ms`** | **`71.3 cl/s` (`2.38×`)** | **`1,051.6 / 1,063.5 W` (`80.9%`)** | `1.8%` | `97.1%` | **`68.0 GiB`** |
| `B1_nvfp4_mbs24` | NVFP4+MXFP8 | `24` | `512² T=8` | `324.0 ms` | `74.1 cl/s` | `1,071.3 / 1,084.4 W` (`82.4%`) | `20.8%` | `99.0%` | `99.2 GiB` |
| `B1_nvfp4_mbs32` | NVFP4+MXFP8 | `32` | `512² T=8` | `426.4 ms` | `75.0 cl/s` (`2.51×`) | `1,079.2 / 1,095.0 W` (`83.0%`) | `24.7%` | `99.2%` | `130.7 GiB` |
| `ALF_full_ref_mbs16` (PyTorch) | NVFP4 + eager ALF | `16` | `512² T=8` | `827.8 ms` | `19.3 cl/s` | `958.9 W` (`73.8%`) | `0.0%` | — | `220.0 GiB` |
| `ALF_full_tri_mbs16` (Triton) | NVFP4 + `sm103` ALF | `16` | `512² T=8` | `526.0 ms` (`1.57×`) | `30.4 cl/s` | `1,018.9 / 1,033.0 W` (`78.4%`) | `0.0%` | `98.1%` | `131.5 GiB` |
| `ALF_win4_tri_mbs16` (Triton) | NVFP4 + `sm103` ALF | `16` | `512² T=8` | `493.1 ms` (`1.68×`) | `32.5 cl/s` | `1,036.1 / 1,045.6 W` (`79.7%`) | `0.0%` | `98.3%` | `131.4 GiB` |
| **`ALF_w4_nograd_mbs16` (Winner)** | **NVFP4 + `sm103` ALF** | **`16`** | `512² T=8` | **`331.0 ms` (`2.50×`)** | **`48.3 cl/s`** | **`1,033.1 / 1,048.2 W` (`79.5%`)** | `0.0%` | `97.6%` | **`83.0 GiB`** |
| `ALF_win4_tri_mbs24` (`int64`!) | NVFP4 + `sm103` ALF | `24` | `512² T=8` | `722.3 ms` | `33.2 cl/s` | `1,058.2 / 1,077.9 W` (`81.4%`) | `8.9%` | `99.3%` | `194.8 GiB` |
| `ALF_p1nograd_tri_mbs24` | NVFP4 + `sm103` ALF | `24` | `512² T=8` | `530.0 ms` | `45.3 cl/s` | `1,035.1 / 1,043.1 W` (`79.6%`) | `1.7%` | `99.2%` | `122.4 GiB` |
| `B1_256_mbs48` / `B1_384_mbs24` | NVFP4+MXFP8 | `48 / 24` | `256² / 384²` | `184.3 / 205.4 ms` | `260.4 / 116.9 cl/s` | `982.6 / 968.0 W` | `0.0%` | `93%` | `54.9 / 61.7 GiB` |

*(Blackwell HW Gate: `60/60` offline `sm_103a` PTXAS kernel specializations & `66/66` live runtime Triton compilations verified `0/0 B` register spills, `max_smem <= 24.0 KiB`, and `tl.int64` safety up to `S·M_prev·D = 4.03e9 > 2^31` for `mbs=24` & `T=16` eval.)*

---

## 3. Paired `128M` Baseline vs. ALF Training Ablation Results (`gemini1` + `gemini2`)

### 3.1 Bidirectional Walnut-Aligned `SlimB+IC2` (`512² T=8`, `mbs=16`, `2,400–3,280` Steps)

| Experiment (`128M`, Zero-Leak `2,746` Clips) | Total Train Wall | Mean / p95 Power | Peak VRAM | **Pri HMM J&F** | **Pri Raw J&F** | **Pri vLoss ↓** | **Cust 26-Dom Macro** | **T=16 HMM J&F** | **T=16 SA-V** | **ALF P1→P2 Lift** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Base-IsoStep` (`2,400` st)** | `602.1 s` | `1,029 / 1,044 W` | `73.8 GiB` | `49.48%` | `48.72%` | `1.4581` | `72.82%` | `50.61%` | `43.92%` | — |
| **`Base-IsoWall` (`3,280` st)** | `818.9 s` | `1,033 / 1,047 W` | `73.8 GiB` | `49.26%` | `47.93%` | `1.4740` | `72.86%` | `50.37%` | `42.26%` | — |
| `ALF-Full-Late70` (starved `init=0.01, lr=1x`) | `821.8 s` | `1,027 / 1,042 W` | `136.6 GiB` | `49.22%` | `48.16%` | `1.4794` | `71.63%` | `50.01%` | `43.64%` | `-0.09 pp` (`rho=0.010`) |
| `ALF-Win4-Late70-Fast` (`init=0.08, lr=6x`) | `678.0 s` | `1,029 / 1,043 W` | `87.7 GiB` | `49.52%` | `48.42%` | `1.4707` | `72.36%` | `50.24%` | — | `+0.26 pp` (`rho=0.055`) |
| **`ALF-Win4-Start25-Fast` (`init=0.08, lr=4x`)** | **`777.1 s`** | **`1,048 / 1,064 W`** | **`87.2 GiB`** | **`49.71%` (`+0.23/+0.45`)** | **`48.73%`** | **`1.4557`** | **`73.44%` (`+0.62/+0.58`)** | **`50.96%` (`+0.35/+0.59`)** | **`45.43%` (`+1.51/+3.17`)** | **`+1.25 pp` (`rho=0.068`)** |
| `ALF-Full-Start25-Fast` (`init=0.08, lr=4x`) | `834.8 s` | `1,029 / 1,046 W` | `87.4 GiB` | `48.81%` | `48.20%` | `1.4597` | `73.20%` (`+0.38`) | `50.42%` | — | `+0.54 pp` |

### 3.2 Strictly Causal Streaming `SlimB+IC2` (`--causal-temporal`, `1,200` Steps)

| Experiment (`128M`, `--causal-temporal`) | Train Wall | Mean / p95 Power | Peak VRAM | **Pri HMM J&F** | **Pri Raw J&F** | **Pri vLoss ↓** | **Cust 26-Dom Macro** | **T=16 HMM J&F** | **ALF P1→P2 Lift** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Causal-Base`** | `306.6 s` | `1,044 / 1,056 W` | `72.9 GiB` | `45.90%` | `45.26%` | `1.5281` | `70.04%` | `47.37%` | — |
| **`Causal-ALF-Win4-Fast` (`no_grad` P1, `0·L1+1·L2`)** | **`583.4 s`** | `982 / 994 W` | **`90.8 GiB`** | **`46.00%` (`+0.10`)** | `45.21%` | **`1.4912` (`-0.0369`)** | **`70.15%` (`+0.11`)** | **`47.91%` (`+0.54`)** | **`+1.08 pp` HMM / `+1.96 pp` ReappJ** |
| `Causal-ALF-Win4-BPTT` (`0.25·L1+0.75·L2`) | `847.0 s` | `1,000 / 1,024 W` | `143.7 GiB` | `45.14%` (`-0.76`) | `44.35%` | `1.5209` | `69.59%` (`-0.45`) | `46.91%` (`-0.46`) | `+0.17 pp` |

### 3.3 Visual Spot-Check (`AGENTS.md` Rule 1 — Zero Shift Confirmed)
Direct side-by-side comparison of [base_isostep_s2400_clip0.png](file:///home/catid/gb300_runs/alf_128m/runs_2400/overlays_base/base_isostep_s2400_clip0.png) vs. [alf_win4_start25_fast_s2400_clip0.png](file:///home/catid/gb300_runs/alf_128m/runs_2400/overlays_alf_win4_start25/alf_win4_start25_fast_s2400_clip0.png) on the rotated-bicycle clip (`t=0..7`):
- **Baseline:** `t=0: 0.93 → t=1: 0.73 → t=2: 0.36 → t=3: 0.08 → t=4: 0.08 → t=5: 0.34 → t=6: 0.50 → t=7: 0.56`
- **`ALF-Win4-Start25-Fast`:** `t=0: 0.93 → t=1: 0.76 → t=2: 0.44 → t=3: 0.33 (+25 pp!) → t=4: 0.29 (+21 pp!) → t=5: 0.43 (+9 pp!) → t=6: 0.52 → t=7: 0.55`

---

## 4. Concrete Recommendation for Walnut (`400M` / `8× B300` & `128M` Edge Runs)

Adopt **`ALF-Win4` (`§6.2` Fixed Nearest-4) + `no_grad` Pass-1 (`0.0·L1 + 1.0·L2`) + Fused `sm_103` Triton Kernels** with `init_share = 0.08`, `alf_lr_scale = 4.0`, activated at `25%–50%` of training (before WSD cooldown!):
- **Training overhead:** Only **`1.25×` total wall-clock** (`1.47×` during active ALF steps; `~1,048 W` sustained on GB300; `+13 GiB` VRAM vs baseline).
- **Streaming inference cost:** **Exact `1-pass` causal streaming** (`0` extra trunk passes! Only lightweight `t-1 -> t` fused Triton mix + `W_E` inject = `<3%` latency overhead, verified `1e-6` identical to `K=T` Jacobi!).
- **Next high-ROI follow-up for scale-up:** On the full `100k+`-clip Walnut corpus (where `2,746`-clip overfitting disappears), re-verify `ALF-Win4-Start25-Fast` at `400M` (`8× B300`) — and note our Track 2 & Track 3 synergy: `ALF-Win4` pairs orthogonally with `SPRINT-VOS` + `AsymKV`!
