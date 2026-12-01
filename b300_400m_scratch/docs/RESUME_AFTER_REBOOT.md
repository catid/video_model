# Resume Handoff Note — Post-Distro-Upgrade & Reboot (`walnut`, 8× NVIDIA B300 SXM6 AC)

**Saved:** `2026-11-30 20:22 UTC` (just prior to `apt-get full-upgrade` + `sudo reboot`)  
**Workspace:** `/home/catid/second` (all project data/checkpoints/caches strictly on `/home`)  
**Swarm Board Head at Handoff:** `#1114` (all 8 GPUs verified `0 MiB / 0%` idle; all pre-reboot evals & Gate-B/precision/aug audits flushed to disk)

---

## 1. Mandatory User Directives & Hard Constraints (DO NOT VIOLATE)

1. **Filesystem Policy:** Use **`/home`** (`/dev/md0p1`, `42T` total / `28T` free) for **ALL** project files, datasets, checkpoints, caches, and temp outputs. **`/` (`/dev/sda2`, `1.8T`) is strictly for root/OS only.** (Already verified `TORCHINDUCTOR_CACHE_DIR` & `TRITON_CACHE_DIR` point to `/home/catid/second/.cache`, and moved `results_vos/audit_data_overlap.py:63` default off `/tmp` → `/home/catid/second/.cache/audit_data_overlap`.)
2. **ZERO Anthropic / Claude Models Anywhere in Swarm:** Never spawn or switch any worker to Opus or Sonnet. Use:
   - **`gemini-4-neon-xhigh`** for coordinator & build/research/eval workers,
   - **`gemini-4-carbon-high`** (`@carbon-bug-check`) for Carbon blind design/code/kernel audits,
   - **`codex exec -m gpt-6.2-astra -c model_reasoning_effort="xhigh" --sandbox read-only --ephemeral`** (driven by `@astra-bug-hunter`) for Astra 6.2 blind code/kernel audits.
3. **Two-Gate Cross-Family Review Discipline:** Run blind Carbon + Astra 6.2 reviews on designs (Gate A) and implemented kernels/code (Gate B) before 8-GPU gates.
4. **100% From-Scratch Policy & Immutability:**
   - NO SAM 2.1, NO DINOv2/v3, NO SigLIP, NO external pretrained backbones, NO banned datasets (`youtube_vos`, `lvos`, `mose`, `burst`, `tao`, `ovis`, `sa_v`).
   - Strictly immutable: `val_videos.json` (`4484cfb5`), `custom_val_videos.json` (`239345de`), `test_videos.json` (`8d6c2212`), `results/`, `results_d4096/` (`baa36e8cd79466a7`), and `/home/catid/autolabel_video`.
   - Always train on the 0-leak manifests: `data/manifests/train_manifest_v{8,9,10_t16}_noleak.json` (CI gate: `.venv/bin/python results_vos/audit_data_overlap.py check`).
   - Supply-chain verifier: `.venv/bin/python results_vos/verify_supply_chain.py` (`HF_HUB_OFFLINE=1`, `PYTHONNOUSERSITE=1`, `weights_only=True`).
5. **Publishing:** Publish verified code/docs/reports strictly inside `b300_400m_scratch/` of `git@github.com:catid/video_model.git` (`main`, `<20 MB` cap, local clone `/home/catid/second/.cache/video_model_repo`; last pushed commit `c4b5b9e` — push pending updates once forwarded SSH agent reconnects).
6. **Hardware / NCCL:** Historically required `NCCL_NVLS_ENABLE=0` on driver `615.71.10` / `libnccl2 2.32.3`. **Re-verify** post-reboot on **`620.70.10` + `nvidia-fabricmanager 620-1` + `libnccl2 2.32.6` + kernel `7.0.0-44-generic`** (keep `NCCL_NVLS_ENABLE=0` as default until an explicit 8-GPU NCCL smoke proves `NVLS=1` is stable).

---

## 2. Step 0 Immediately After Reboot — System & Environment Verification

Run these 4 fast sanity checks before launching any workers or GPU runs:
```bash
# 1. Verify kernel 7.0.0-44-generic, NVIDIA 620.70.10, fabricmanager, and 8x B300
uname -r
nvidia-smi --query-gpu=index,name,driver_version,memory.total,power.limit --format=csv
systemctl status nvidia-fabricmanager --no-pager | head -n 12
dkms status

# 2. Verify /home disk space & zero-leak + supply-chain gates
df -h / /home /tmp
CUDA_VISIBLE_DEVICES="" .venv/bin/python results_vos/audit_data_overlap.py check
CUDA_VISIBLE_DEVICES="" .venv/bin/python results_vos/verify_supply_chain.py

# 3. Verify PyTorch 2.15 + CUDA + Triton + 8-GPU NCCL allreduce smoke (both NVLS=0 and test NVLS=1!)
NCCL_NVLS_ENABLE=0 .venv/bin/torchrun --standalone --nproc_per_node=8 -c \
  "import os, torch, torch.distributed as dist; dist.init_process_group('nccl'); r=int(os.environ['LOCAL_RANK']); torch.cuda.set_device(r); x=torch.ones(1024, device='cuda'); dist.all_reduce(x); assert int(x[0].item())==8; dist.destroy_process_group(); print(f'rank {r} OK')"

# 4. Check forwarded SSH agent (if present, sync docs/code to catid/video_model/b300_400m_scratch/)
ssh-add -l || true
```

---

## 3. Verified State & Saved Artifacts on `/home/catid/second`

### A. Clean Gen 10B Champions (`results_vos/gen10b_full/`, 8/8 PASS, `*_noleak` + strict causal ROI-zoom, `43G` kept)
All 8 `checkpoint.pt` files + `g10b_2_slimb_ic2_v9_flagship/fork_step3144` are intact on `/home`:
- **`g10b_4_slimb_s8win2_ring_v9`** (`C2`, `101.1 ms` `512²`): **Pri MS-640 `62.91%`** *(NEW #1!)*, Pri EMA `58.37%`, Cust MS-640 `80.01%`. Day-1 DAVIS-17 streaming (`strict N=1, W=8`, raw `512²` no-TTA): `67.63%` official / `68.33%` internal, **#1 `reapp_J 34.86%` (`@5 15.38%`)**.
- **`g10b_2_slimb_ic2_v9_flagship`** *(has `fork_step3144` saved!)* (`104.3 ms` `512²`): **Pri EMA `58.58%`**, Ev3TTA `62.18%`, Pri MS-640 `62.75%`, **Cust MS-640 `80.55%` (`80.68%` comp)**. **#1 Day-1 DAVIS-17 streaming:** **`69.12%` official merged (`69.77%` indep) / `70.05%` internal indep** (`-0.61 pp` vs sparse, `[31..100] 61.88%`).
- **`g10b_1_slimb_v9_flagship`** (`97.9 ms` `512²`): Pri MS-640 `62.32%`, Cust MS-640 `80.07%`; DAVIS-17 streaming `68.28%` official / `68.78%` internal indep (`80.9 ms/obj-fr`).
- **`g10b_8_mo_idbank_k3_corr_aux_v9`** (`K=3`, `zclip 7.5`, `134.0 ms`): DAVIS `71.62%`, Cust MS-640 `80.41%`; DAVIS-17 `K=1` streaming `64.95%` (lowest flicker `0.0766`, lowest `absFP 10.13%`).
- Full audit & streaming results:
  - `docs/gen10b_full_audit.md`, `results_vos/vos_leaderboard.md`, `results_vos/figures/vos_gen10b_full_comparison.png`
  - `results_vos/streaming/davis17_day1/consolidated_summary.json`

### B. Completed & Audited Implementation Ready for Pass-2 Fixes
1. **Blackwell `AttnRes` (`arXiv:2603.15031`) Kernels & Presets:**
   - `src/second_opt/vos/attnres_triton.py` (`70/70` Pytest PASS, `0` spills across `132` kernels, `14.5×–20.1×` faster & `6.4×–14.0×` less VRAM than naive PyTorch, FP64 `gradcheck <= 1e-12`, CUDA-Graph safe, direct Wave-6 NVFP4+Gluon `phase2_merge_mlp`).
   - `src/second_opt/vos/models.py` (`85/85` PASS, 5 clean 1-var presets: `attnres_n4`, `attnres_blk`, `attnres_full_dualtap`, `s8win2_attnres_full_dualtap`, `ic2_attnres_full_dualtap`; `48/48` MXFP8; `[6]*8` ZeRO-1 `1.0000×`).
2. **B300 Power Utilization (`996.9–1,001.5 W / 1,100 W`, `91%` TDP):**
   - `results_vos/profile_b300_power.py` & `docs/b300_power_utilization_profile.md`
   - Landed: `PromptPatchEmbed.{rgb_proj, prompt_proj}` zero-copy `F.linear` (`-7.24 ms` @ `mbs=8`), `hyena_nd.py:3921` cache `320M → 1.2B` (`-2.93..-4.37 ms` @ `mbs>=12`), `nvfp4_mlp.py:716` `[A01]` BF16 parity, Dynamic ProgRes Batch Scaling (`--prog-res-mbs`, `--prog-res-lr-mults`, 4-tuple `SelfCalibratingStepBudget`, `check2_offset_steps=60`, single-DataLoader GPU stacking; `docs/dynamic_mbs_scaling_theory.md`).
3. **All 4 Pre-Reboot Blind Audits & Transfer Specs Saved to Disk:**
   - **Carbon Gate B (`docs/carbon_gate_b_code_review.md`):** `0` P0, `5` surgical P1s (`[CARBON-GB-P1-1..5]`) + 5-item `AttnRes` Pass-2 speedup (`22–31 ms → ~4–11 ms` E2E, `-3.5 GiB` VRAM).
   - **Astra 6.2 Gate B (`docs/astra_gate_b_code_review.md`):** **`1` P0 + `8` P1s + offline `sm_103` CUBIN SASS disassembly** (`K5a` has **`71 BAR.SYNC` + `36/36` SMEM redist + `180` shuffles/CTA** vs `0` in `K2`!).
   - **Carbon `autocast(bf16)` Precision Audit (`docs/autocast_bf16_bmm_audit.md`):** **`21` live Tier-1 silent BF16 downcasts** across Gen 10B & Gen 11 presets (`<0.05 ms` to fix!) + `19` Tier-2 sites + `MemQualityHead` pure monotone attenuation.
   - **Pro6k (`hyena_attn_128m`) Aug & Eval Transfer Spec (`docs/foureyes_aug_and_precision_transfer.md`):** 0-LOC ablations (`copy_paste_prob=0.0`, `temporal_stride_prob=0.30`), `~0.00 ms` Triton **Moving Occluder Sweep** (`occluder_sweep_prob=0.25`) + **Downscale AA (`W22-AUG-1`)** + **Smooth Camera Affine (`P1`)**, and exact Pro6k streaming metrics (`JF_reappear@{1,5,10}`, Chan's parallel OLS `decay_slope_per_100f`).

---

## 4. Exact Post-Reboot Execution Plan (Priority Order)

### Phase 1 — Parallel Pass-2 Bug Fixes + Kernel Speedups + Precision/Aug Wins (3–4 Disjoint Workers, ~20–30 min)
1. **Lane A (`@sys-perf-architect`, GPU `0`) — `src/second_opt/vos/attnres_triton.py` + `nvfp4_qkv.py` + `nvfp4_mlp.py`:**
   - **Fix ALL Gate-B P0/P1 blockers first:**
     - `[GB-P0-1]` Key every pointer argument's dtype in `_fast_triton_launch` (`K2`/`K4`/`K5a`/`K5b`), save forward-rounded `p`/`regs` for `K4`, cast returned grads to input dtypes.
     - `[GB-P1-2]` Fix `NORM0_MODE == 1` Tap-0 backward sign reversal (reconstruct `xhat` from exact forward input & precision).
     - `[GB-P1-5]` + `[GB-P2-1]` Round FP32 weights to BF16 in-register on `nvfp4_qkv.py` `PACK_MODE==0`, and gate `[A01]` in `nvfp4_mlp.py` with explicit `IS_WEIGHT`.
     - `[GB-P1-7]` Add `first_regs` interleaved-slot guard to `phase2_merge_mlp` + `[GB-P2-7]` stop rotating `amax_ring` under `torch.no_grad()`.
     - `[CARBON-GB-P1-2/3/4]` & `[GB-P1-3]` GPU `uint32` SR seed buffer (CUDA-Graph safe), `get_stats()` schema + `alpha_p`, `queue_callback(tape.p1_grads.clear)` for selective `autograd.grad`.
   - **Land Pass-2 `AttnRes` Blackwell Kernel Speedups (targeting `22–31 ms → ~4–10 ms` E2E & `-5..8 GiB` VRAM!):**
     - **Astra SASS root-cause fix for `K5a`:** direct warp row ownership + predicated lane-0 scalar store to eliminate all **`71 BAR.SYNC` barriers + `36` SMEM redistributions** (`-0.56..-1.59 ms`).
     - **Astra `K5b` same-consumer `(f_mix, f_mlp)` pairing** (`-1.88..-2.97 ms`, `-9.50 GiB` HBM) stacked with **Carbon's `w_sum` VGPR fold + `evict_first` + `12×` strided `[B, R+L_tok, D]` views in `K1/K3/K4` + `1× tf32` `K1b`/`K5b-ii` + zero-copy `c=None` commit + K3 pre-norm recompute in K4 + un-serializing `K4`/`K6`**.
2. **Lane B (`@mixer-researcher`, GPU `1`) — `src/second_opt/vos/models.py` + `hier_rec_mem_triton.py`:**
   - Fix `[CARBON-GB-P1-1]` (`'H'` block 2D `_drop_path` reshape), `[GB-P1-4]` (`grad_checkpoint` cold-site recompute), `[GB-P2-2]` (`AttnResRouter._apply` FP32 `queries` & `.grad`), and fuse `Block N=4` `b_pos==1` + strided `[B, R+L_tok, D]` calls.
   - Fix **ALL Tier-1 & Tier-2 `autocast(bf16)` silent downcasts (`docs/autocast_bf16_bmm_audit.md`)**:
     - `[AMP-P1-1]` `PromptAnchorTokenizer._masked_spatial_pool` (`models.py:14233`)
     - `[AMP-P1-2]` `DualPathS4PromptSkip.forward` (`models.py:9948–9953`)
     - `[AMP-P1-3]` `DecoderIterCorr2Pass.forward` (`models.py:10742–10896`)
     - `[AMP-P1-4]` `HighResBoundaryStem:7710`, `PromptPatchEmbed:7868–7870`, `MidTrunkDualCorrBlockV3:19922`
     - `[AMP-P1-5]` `ObjPtrCrossAttnMid` & `MemQualityHead` (`9` sites in `hier_rec_mem_triton.py:2058–2336`)
     - `[AMP-P1-6]` `_PyTorchAttnResSession` (`models.py:7989–8090`)
     - `[AMP-P2-1..3]` `SelfBootstrappedMultiFrameBank`, `FlowGuidedS8AnchorCorr`, `CutieDRMSlotModule`
   - Upgrade `MemQualityHead` (`hier_rec_mem_triton.py:2416`) to Pro6k Wave-22 **pure monotone attenuation** `(1.0 - gate_pos * (1.0 - q_score)).clamp(0.2, 1.0)` (no amplification above `1.0`).
3. **Lane C (`@vos-arch-researcher`, GPU `2`) — `src/second_opt/vos/vos_aug_triton.py`, `train_vos.py`, `synthetic_t16.py`, `metrics.py`, `loss_kernels_q4.py`, `scripts/run_vos_study.py`:**
   - Fix `[GB-P1-6]` (`run_vos_study.py` external calibration for `--prog-res-mbs 16,8,4` & `512:16:0.25`), `[CARBON-GB-P1-5]` / `[GB-P1-1]` (guard `multi_obj_k>1` vs `T=16` & Stage-0 `mono_t16_to_t8_prefetcher`), `[GB-P1-8]` (fork-resume RNG/NVFP4 state), `[GB-P2-9]` (S15 amax reset on stage transitions), `[GB-P2-10]` (rectangular `resize_vos_batch_gpu`), and `[AMP-P2-4]` (`autocast(enabled=False)` on non-Q4 loss fallbacks).
   - Fuse Pro6k's **`~0.00 ms` Moving Occluder Sweep (`--occluder-sweep-prob 0.25`)** + **Downscale AA (`W22-AUG-1`)** + **Smooth Camera Affine (`--camera-affine-prob 0.35`)** into `vos_aug_triton.py` per `docs/foureyes_aug_and_precision_transfer.md` (`§2`–`§3`).
4. **Lane D (`@recipe-researcher`, CPU/GPU `3` — optional in parallel or right after):**
   - Add Pro6k-exact streaming metrics (`JF_reappear@{1,5,10}`, `decay_slope_per_100f`, `absent_fp_rate_0p1pct`) to `results_vos/eval_vos_streaming.py` (`docs/foureyes_aug_and_precision_transfer.md §4`).

### Phase 2 — Quick Re-Audit (Carbon + Astra 6.2 Focused Pass-2 Diff Check)
- Verify all Gate-B P0/P1 items closed, `0` spills, FP64 gradcheck PASS, CUDA-Graph PASS, full pytest suite PASS.

### Phase 3 — High-Value 8× B300 GPU Campaigns (Keep GPUs Pegged at `~1,000 W / 1,100 W`!)
1. **Quick Wins (~12 min total on 8× B300):**
   - **Full 325-video Streaming Eval (`~3 min`, 8 GPUs):** Run `eval_vos_streaming.py` across `DAVIS-17`, `SA-V`, and `LVOS v2` on `g10b_2`, `g10b_4`, `g10b_1` (plus `--mem-policy spread` ablation on `g10b_4` to recover its `-2.90 pp` sparse→dense drop!).
   - **`g10b_2` Fork-After-Rewind Soup (`~9 min`, 8 GPUs):** Launch `results_vos/specs/gen10b_fork_soup_template.json` from `g10b_2_slimb_ic2_v9_flagship/fork_step3144` → uniform EMA soup + 3-way ensemble (`g10b_2_fork_soup + g10b_4 + g10b_8`).
2. **Gen 11 `AttnRes` + High-Power Dynamic-MBS (`1,000+ W`) + `autocast(bf16)` + Pro6k Augs (`120 s` Gate → `600 s` Full Showdown on 8× B300):**
   - Clean 1-var matrix comparing:
     - `SlimB+IC2` baseline (with `autocast(bf16)` fix)
     - `+ AttnRes Block N=4` vs `+ AttnRes Block N=8` vs `+ AttnRes Full Dual-Tap` (with Pass-2 fast kernels!)
     - `+ Dynamic ProgRes MBS` Option A (`16/8/4`, `939 W`, `+33.9%` `512²` steps) vs Option B (`16/8/8`, `~1,000 W`, `+61.5%` `512²` clips)
     - `+ Moving Occluder Sweep (0.25)` + `copy_paste_prob=0.0` + `temporal_stride_prob=0.30` + `Downscale AA / Camera Affine (0.35)`
     - `+ S8-Win2-Ring + IC2` composite (`g10b_4` reappearance + `g10b_2` long-video stability!)
3. **Multi-Hour Scaled Convergence Run (`1 hr` → `3 hr`, 8× B300):**
   - Take the verified Gen 11 champion and scale using `@opt-theorist`'s Power-Lines recipes (`docs/gen10b_post_soup_and_multi_hour_opt_plan.md`) + optional Stage-2 `T=16` / Chunk-Carry polish!

---

## 5. Pending Housekeeping After Reboot
- Re-enable hourly dataset sync check (check `autolabel_video` once SSH agent is forwarded).
- Push all new verified docs/code/leaderboards (`Gen 10B` streaming + `AttnRes` + Power + Audits) to `b300_400m_scratch/` in `catid/video_model` once SSH agent reconnects.
- Keep `/home/catid/second/.cache` periodically trimmed and NEVER leave scratch/artifacts on `/` or `/tmp`.
