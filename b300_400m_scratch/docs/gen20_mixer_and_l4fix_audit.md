# Gen 20 Audit: ImageNet Norm Streaming Fix (`74.25%` WR), `H4-K4` L4 Cure, Fixed `sm103_trunk_pack`, and Gen 20C Controlled Fair Tuning (`61.73%`)

**Date:** 2026-12-03  
**Hardware:** 8× NVIDIA B300 SXM6 AC (`275,040 MiB` HBM3e, `1,100 W` TDP, `NCCL_NVLS_ENABLE=0`)  
**Dataset:** Frozen `train_manifest_v9_noleak.json` (`91,314` clips, `sha256: 9fd02f2e6705`) + `val_videos.json` (`4484cfb5c484`) + `custom_val_videos.json` (`239345defbce`); minted `train_manifest_v9_r3_noleak.json` (`91,308` clips, `0/246` `v2.3_r3` leaks, `sha256: af87c3c72dd0`) for Gen 20D+.  
**Compliance:** 100% from-scratch (zero SAM 2.1, zero DINOv2/v3, zero SigLIP, zero proprietary wheels — rejected closed `subquadratic-ops-torch-cu13` wheel).

---

## 1. P0 Streaming Eval Discovery: Missing ImageNet RGB Standardization (`+1.81 to +2.29 pp` Zero-Retrain Jump!)

Dual full-codebase audits (`carbon-nvsubq-audit` `#1272` + `astra-nvsubq-audit` `#1271`) uncovered a critical P0 bug in `results_vos/eval_vos_streaming.py`: streaming inference divided `uint8` frames by `255.0` (`[0, 1]`) without applying the ImageNet mean/std (`((rgb/255) - mean)/std`, `[-2.12, +2.64]`) used in training (`vos_aug_triton.py`) and clip-val (`data.py`), compressing RGB patches and Sobel edges by `4.44×`.

We fixed this with `--rgb-norm {auto,imagenet,minus1_1,none}` (auto-reading checkpoint metadata, verified `2.38e-7` parity vs `gpu_vos_augment(training=False)`), plus Astra's P1 `refresh_bf16_shadows_from_weights()` once-at-load fix (stopping `3.375 GiB` expert BF16 recast per forward), `--protocol both` DAVIS reuse, and `model.config.t_len` / `rgb_norm` in `config_hash`.

### New All-Time 325-Video Strict Causal Streaming World Record (Zero Retrain!)

| Checkpoint | Eval Config (`N=1` Strict) | **Macro HMM-v3b** | **Macro Raw** | **Macro Indep** | DAVIS-17 | LVOS v2 (`L_rJ`) | SA-V (`S_rJ`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`g18_gmoe_2hr_t16_soup_2way`** | **`W=16 hflip_ms640 spread` + `conf_clamped (w_ms=0.65)`** | **`74.41%`** (`+2.08`) | **`73.76%`** (`+1.93`) | **`73.77%`** | **`84.04%`** (`+2.10`, first `>84%`!) | **`69.89%`** (`+3.11`, `61.5%`) | **`69.28%`** (`+1.02`, `52.1%`) |
| `g18_gmoe_2hr_t16_soup_2way` | `W=16 hflip_ms640 spread` (`mean`, `imnorm`) | `74.25%` (`+1.92`) | `73.64%` (`+1.81`) | `73.66%` | `83.81%` (`+1.87`) | `69.77%` (`+2.99`, `61.4%`) | `69.17%` (`+0.91`, `51.9%`) |
| **`g18_gmoe_2hr_t16_soup_2way`** | `W=16 none spread` (1-pass, `imnorm`) | **`72.38%`** (`+1.81`) | **`71.15%`** (`+1.70`) | `71.12%` | **`82.12%`** | **`67.70%`** (`59.0%`) | **`67.33%`** (`50.0%`) |
| *Mode-A `two_timescale` ablation* | `W=16 none two_timescale (mk6 / mk8)` | `70.67% / 70.80%` | `69.54% / 69.68%` | `69.64% / 69.76%` | `80.28%` | `65.09% / 65.48%` | `66.63%` |
| *Old buggy `[0,1]` ref* | `W=16 hflip_ms640` (pre-fix) | `72.33%` | `71.83%` | `71.97%` | `81.94%` | `66.78%` (`56.7%`) | `68.26%` |

- Even **single-pass `tta=none` (`72.38%`)** beat our previous 4-view TTA record (`72.33%`)!
- Porting Gen 9 **`conf_clamped` (`w_ms=0.65`) MS-640 TTA** into `eval_vos_streaming.py` (`0.000e+00` unit parity vs `train_vos.py`) delivered a clean **3/3 dataset sweep zero-retrain (`+0.16 pp` HMM to `74.41%`, `+0.12 pp` Raw to `73.76%`, first `>84.0%` full-res DAVIS-17 at `84.04%`)** with `0` extra FLOPs.
- **Mode-A `two_timescale` ablation (`-1.58..-1.71 pp` vs `spread`):** Because Walnut's Mode-A teacher uses RGB-only sliding windows (only slot `0` carries a prompt mask), `two_timescale` dropping early frames breaks the uniform-stride RGB tracking bridge from `t=0`; `W28-P2 two_timescale` belongs on mask-encoded KV memory banks (our Phase 7 `128M` stateful student).

---

## 2. True ImageNet-Norm Gen 19B vs Gen 20B Verdict (`H4-K4` L4 Router Cure Verified)

Re-evaluating Gen 19B and Gen 20B with corrected ImageNet normalization reversed the misleading pre-fix comparison:

| Arm (`600 s`, `v9_noleak`, `W=8 none spread`) | Arch / Settings | Steps | **HMM-v3b** | **Raw** | **Indep** | Notes |
|---|---|---:|---:|---:|---:|---|
| `g19b_0` (`H2-K4` ref) | `2H:2G:4A`, `emp=0.30, s=1.0` | `3,344` | `61.90%` | `61.30%` | `61.48%` | Baseline `H2-K4` (`+510` more steps than `4H:4A`) |
| `g20b_0` (`H2-K4` cured) | `2H:2G:4A`, `emp=0.40, s=0.5` | `3,330` | `61.34%` | `60.76%` | `60.96%` | `-0.56 pp` from `emp=0.40, s=0.5`! |
| `g19b_2` (`H4-K4` collapsed L4) | `2H:2G:4A`, `emp=0.30, s=1.0`, L4 G3 dead | `3,005` | `60.67%` | `59.97%` | `60.15%` | Pre-cure (`vio=15.0, dead=89.1%` in G3) |
| **`g20b_1` (`H4-K4` cured)** | `2H:2G:4A`, `emp=0.40, s=0.5`, L4 cured | `2,960` | **`61.21%`** | **`60.63%`** | `60.88%` | **`+0.54 pp` HMM / `+0.66 pp` Raw / `+1.82 pp` SA-V** over `g19b_2`! |
| **`g20b_4` (`H4-K4 4H:4A`)** | `HHAAHHAA`, `emp=0.40, s=0.5` | `2,811` | `61.17%` | **`60.69%`** | **`61.02%`** | `#1` Gen 20B `H4-K4` Raw/Indep/LVOS (`54.55%`) despite `-149` fewer st |
| `g20b_5` (`H4-K4 4H:4A`) | `HAHAHAHA`, `emp=0.40, s=0.5` | `2,766` | `60.96%` | `60.42%` | `60.76%` | Lowest `L_aFP` (`49.0%`) |

---

## 3. Open-Source `ae84b63` Port + Fixed `sm103_trunk_pack` (`-3.5..-4.1 ms/st` Verified) & P0 Codebase Fixes

1. **Rejected proprietary `subquadratic-ops-torch-cu13` wheel** (`LicenseRef-Proprietary`, 228 MB closed binary with `apache-tvm-ffi`/`warp-lang`). Ported open-source `ae84b63` fixes (`clamp_with_inward_grad`, float64 coords, FP32 accum + `34/34` `AutocastCUDA`) while dispatching cleanroom owned CUDA/Triton `sm_103` FFT to `2× GB300` (`gemini1`, already pilot-benchmarked `2.484 ms` beating `subq_ops` `2.651 ms` by `1.07×`!).
2. **Fixed `apply_sm103_trunk_pack` (`src/second_opt/vos/sm103_speedups/__init__.py`):** Disabled double-wrapping `gluon_nvfp4`/`gluon_opt2_hpre`/`wave13_mxfp8` (which regressed `+5.63 ms`), keeping ONLY `gluon_hyena_fft64=True` + `fused_resid_memset=True` (`Priority 5b`). Fresh-process 8-GPU DDP benchmark verified **`-3.5..-4.1 ms/st` lossless** on `4H:4A HHAAHHAA` (`237.4 → 233.9 ms`, `721 TF/G`, `+46` steps in 600s) and `-2.4..-3.3 ms/st` on `2H:2G:4A` (`225.4 → 223.0 ms`, `756 TF/G`).
3. **Landed Carbon + Astra P0/P1 fixes (`77/77` GPU pytest PASS + `4/4` new unit suites PASS):**
   - `gmoe/layers.py`: fixed detached BF16 shadow freeze on small-expert Gluon path (`<=256`) + normalized sigmoid Shannon entropy `H ∈ [0, 1]`.
   - `models.py` + `gdn2.py`: fixed `causal_temporal=True` with `R > 0` prefix future-frame leak (`0.000e+00` verified leak in both A & G).
   - `data.py`: fixed `multi_obj_k > 1` CPU fallback RGB normalization + wired end-to-end `--rgb-norm {imagenet,minus1_1}` (`1.19e-7` remap parity).
   - `run_vos_study.py`: added resume validation on `model_kwargs`, `empty_max_logit_weight`, and `rgb_norm`.

---

## 4. Gen 20C Controlled 9-Arm Fair Tuning & Ablations (`600.0 s`, `v9_noleak`, `0` Spikes)

Every arm ran `600.0 s` on 8× B300 (`v9_noleak`, `ae84b63` + fixed `sm103_trunk_pack`, `0` spikes across all 9 arms), then full 325-video strict causal streaming (`W=8 none spread + HMM-v3b --rgb-norm auto`):

| Rank | Run (`H4-K4`, `964.5M / 398.2M` act) | Isolated Change vs `g20c_1` | Steps (`ms`) | Clip EMA / MS-640 | **325-vid HMM-v3b** | **325-vid Raw** | **325-vid Indep** | DAVIS | LVOS (`L_rJ`) | SA-V (`S_rJ`) | Dead% / Vio |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **🏆 1** | **`g20c_2_hhaahhaa_emp03_s10`** | **`router_logit_scale=1.0`** (`emp=0.30`) | `2,834` (`218.1`) | `58.86% / 62.66%` | **`61.73%`** | **`60.92%`** | `61.04%` | **`73.19%`** | `54.61%` (`43.1%`) | `57.39%` (`37.1%`) | `0.1% / 7.68` |
| **2** | **`g20c_7_hhaahhaa_emp03_rgb_minus1_1`** | **`rgb_norm="minus1_1"`** (`s=0.5`) | `2,815` (`220.3`) | `58.87% / 62.53%` | **`61.52%`** | `60.79%` | `60.93%` | `72.47%` | `54.95%` (`43.5%`) | `57.16%` (`36.7%`) | `0.2% / 8.12` |
| 3 | `g20c_1_hhaahhaa_emp03_s05_base` | `HHAAHHAA`, `emp=0.30, s=0.5` | `2,852` (`217.8`) | `58.51% / 62.44%` | `61.50%` | `60.66%` | `60.86%` | `72.28%` | `54.19%` (`42.7%`) | **`58.04%`** (`38.7%`) | `0.9% / 5.18` |
| **4** | **`g20c_3_hahahaha_emp03_s05`** | **`4H:4A HAHAHAHA`** (`s=0.5`) | `2,824` (`219.8`) | **`59.29% / 63.00%`** | `61.40%` | **`60.92%`** | **`61.10%`** | `72.47%` | `54.12%` (`41.1%`) | `57.62%` (`37.2%`) | `0.2% / 10.19` |
| 5 | `g20c_6_hhaahhaa_emp03_lr044_aux22` | `lr=0.044, aux_lr=2.2e-3` | `2,856` (`217.6`) | `58.79% / 62.34%` | `61.11%` | `60.42%` | `60.58%` | `71.65%` | `54.17%` (`43.4%`) | `57.50%` (`37.3%`) | `2.6% / 8.61` |
| 6 | `g20c_8_hhaahhaa_emp03_hyena_paper_fix` | `hyena_paper_init + reg_mlp` | `2,740` (`225.3`) | `58.14% / 62.32%` | `61.11%` | `60.55%` | `60.70%` | `71.40%` | **`54.99%`** (`43.8%`) | `56.93%` (`38.3%`) | `0.5% / 7.31` |
| 7 | `g20c_0_hhaahhaa_emp04_s05_anchor` | `emp=0.40` (Gen 20B control) | `2,857` (`219.0`) | `58.88% / 62.13%` | `60.98%` | `60.50%` | `60.62%` | `71.73%` | `53.81%` (`41.9%`) | `57.38%` (`36.5%`) | `0.0% / 6.70` |
| 8 | `g20c_5_2h2g4a_emp03_aux143` | **`2H:2G:4A`** (`aux_lr=1.43e-3`) | `2,993` (`207.7`) | `58.79% / 61.78%` | `60.92%` | `60.30%` | `60.52%` | `70.97%` | `54.51%` (`42.8%`) | `57.29%` (`36.6%`) | `1.5% / 7.95` |
| — | `g20c_4_2h2g4a_emp03_aux193` | `2H:2G:4A` (`aux_lr=1.93e-3`) | `2,985` (`208.4`) | `58.10% / 61.89%` | *(pruned)* | — | — | — | — | — | `0.8% / 6.36` |

### Decisive Conclusions & Promotions for Gen 20D+
1. **`4H:4A` decisively beats `2H:2G:4A` by `+0.81 pp` HMM / `+0.62 pp` Raw / `+2.22 pp` DAVIS** (`g20c_2` `61.73%` vs fair-tuned `g20c_5` `60.92%`) despite `-159` fewer steps! Even vs `H2-K4` (`g19b_0` `61.90%` at `3,344` st), `4H:4A` (`61.73%` at `2,834` st) is already within `0.17 pp` with `-510` fewer steps — BEFORE `gemini1`'s cleanroom `sm_103` FFT/`A→H` speedups!
2. **`empty_w=0.30` beats `0.40` by `+0.52 pp` HMM-v3b** (`61.50%` vs `60.98%`, `g20c_1` vs `g20c_0`), directly validating Carbon's 4-way absent-frame pile-up diagnosis (`docs/vos_loss_and_rfdetr_research.md`) ahead of Gen 20D.
3. **`router_logit_scale=1.0` beats `0.5` by `+0.23 pp` HMM / `+0.26 pp` Raw / `+0.91 pp` DAVIS** (`61.73%` vs `61.50%`, `dead=0.1%`, `0` spikes) — `s=0.5` is unnecessary once per-group `RMSNorm(512)` + `tanh` softcap + `router_lr=3e-4` cure L4 collapse. Combined `emp=0.30 + s=1.0` gained **`+0.75 pp` HMM / `+0.42 pp` Raw**.
4. **`rgb_norm="minus1_1"` beat matched ImageNet on all 3 macro streaming metrics** (`61.52%` vs `61.50%` HMM, `60.79%` vs `60.66%` Raw, `60.93%` vs `60.86%` Indep, `+0.76 pp` LVOS) with zero ImageNet constants.
5. **`4H:4A HAHAHAHA` (`g20c_3`) tied `#1` Raw (`60.92%`) and took `#1` Indep (`61.10%`) even at `s=0.5`** (`+0.26 pp` Raw over `HHAAHHAA` `g20c_1`). Testing `HHAAHHAA` vs `HAHAHAHA` at locked `s=1.0 + emp=0.30` (and `[-1, 1]`) rolls cleanly into Gen 20D.
6. **Pruned:** `lr=0.044/aux=2.2e-3` (`-0.39 pp`, `dead=2.6%`) and `hyena_registers_in_mlp` (`+7.5 ms` token tax, `-0.39 pp` overall, though `hyena_paper_init_fix` alone scored `#1` LVOS `54.99%` / `L_rJ 43.8%` and warrants a zero-overhead isolated test later).
7. **Firewall `v2.3_r3` Compliance:** Minted `data/manifests/train_manifest_v9_r3_noleak.json` (`91,308` clips, excluding `sav:sav_025/sav_025411` & `sav:sav_034/sav_034008`, `0/246` leaks; `v10_t16_noleak` confirmed `0/246`).
