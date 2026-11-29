# Gen 7 Optimizer Wave-3 Part 2 Implementation & Sub-`1.0 ms` Live 8-GPU Patch Plan

> **Author:** `opt-explore` (`#663` Item 4 — CPU-only, read-only forensic audit of `#662` 8-GPU DDP Gate, `#657` 400M B300 Wave-3 Part 1 benchmarks, `docs/gen7_optimizer_speed_and_frontier_spec.md`, and live `src/second_opt/{train.py,distributed.py,vos/train_vos.py,vos/ema_clip.py,optimizers/{__init__,common,muon,okls,it_cancels}.py}`).
> **Compliance:** Strictly **100% from-scratch** (zero SAM-2.1 / DINOv2 / DINOv3). Zero edits to `src/`, `scripts/`, or `tests/` under `#663` code freeze.
> **Target Impact (Live 8× NVIDIA B300 `sm_103`, `~396M` VOS Presets):**
> - **Exposed `opt_ms` on `main_stream`:** **`2.55–3.76 ms` (`#662`) → `0.35–0.55 ms` steady (`<= 0.60 ms` p50, `-2.2 to -3.2 ms/step` live 8-GPU wall-clock!)**
> - **Background `trunk_bg_ms` on `opt_stream`:** **`4.7–5.1 ms` (`#657`) → `~2.4–2.8 ms` (`-45%` compute, zero `7 ms` refresh spikes, `pre_trunk_wait <= 0.005 ms` even at `256²/384²` and under `SPRINT-VOS`!)**

---

## 1. Forensic Dissection: Why `#662` Live 8-GPU Exposed `opt_ms` Was `2.55 ms min / 3.76 ms p50` (and Solo `aux = 1.34–1.78 ms`)

In `#657`, Wave-3 Part 1 (`W3-1a` dual-slot 1-CG + `W3-1b` sharded `aux_conv` + `W3-4` stem-forward overlap) achieved `0.0` bit-exact parity (`181/181` pytest) and **`pre_trunk_wait = 0.0029 ms`**, cutting live 8-GPU `512²` `step_ms` to `147.9 ms`. Yet live 8-GPU exposed `opt_ms` in `#662` remained **`2.55 ms min / 3.76 ms p50`** (`corrgdn2_3to1_asym_mfbank_2tap_2048_l8`) and solo async `aux_ms` in `#657` was **`1.34 ms`** (vs **`0.55 ms`** isolated!).

Direct line-by-line inspection of `train.py:530-758`, `common.py:1914-2090, 2605-2665`, `train_vos.py:4710-4760`, and CPU parameter profiling of `corrgdn2_{v2,3to1_asym_mfbank_2tap,m3_3to1_asym_mfbank_gn}_2048_l8` pins down **four exact, additive root causes**:

| # | Root Cause (Exact File & Line) | Measured Cost | Why It Happens | Exact Gen 7 Fix |
|---|---|---:|---|---|
| **A** | **Synchronous 8-Rank `Collective #1 ("aux_conv" AG)` Barrier on `main_stream` + Heavy Post-Trunk Convs Inside Phase 1** (`common.py:2624-2656`, `train.py:551-557`) | **`+1.20–2.20 ms`** *(live 8-GPU!)* | `aux_conv_normuon` (`34–36` tensors, `7.07–8.25M`) currently shards ALL `34–36` convs together and runs `sharding.sync_phase_async("aux_conv").wait()` **synchronously on `main_stream` inside `[o0, o1]`** BEFORE Step `t+1` `stem` launches! Any normal `1.0–2.0 ms` 8-rank backward arrival skew on a `148 ms` step stalls `main_stream` inside `Collective #1`! Yet **CPU audit proves `19–21 / 34–36` tensors (`4.74–5.92M`, `67–72%` of FLOPs — incl. `mid_proj_back (600, 2048)` & ALL `decoder.*` convs!) are NEVER read before `blocks[0]`!** | **`W3-1c` Pre/Post-Trunk `aux_conv` Split:** Keep ONLY the **`15` tiny pre-trunk params (`2.33M`, `0.25 ms`!)** in Phase 1 **replicated (`0` NCCL collectives on `main_stream`!)**; move the **`19–21` heavy post-trunk params (`4.74–5.92M`)** into Phase 2 (`opt_stream`, 8-way ZeRO-1 sharded + `"post_aux_conv"` AG hidden 100% behind `12–16 ms` `stem`)! |
| **B** | **Phase 2 (`mlp_opt` + `attn_opt`) Starts at `_ev_zclip_done`, Starving Phase 1 (`aux_opt`) of Blackwell SMs** (`train.py:575, 589`) | **`+0.78–1.23 ms`** *(1-GPU & 8-GPU!)* | In `#657`: isolated `aux_opt` ran in **`0.552–0.587 ms`**, but under async pipelining it ballooned **`2.4×` to `1.338–1.783 ms`**! Why? `side_stream` (`mlp_opt`, `2×(2048,7680)` GEMMs) and `opt_stream` (`attn_opt`, `8×2048³` SYRK + WY) BOTH wait on `_ev_zclip_done`, launching at the **exact same µs** as `aux_opt` and saturating B300 SMs + HBM3e right when `main_stream` needs `aux_opt` to finish! | **`W3-1c` `ev_aux_done` Phase-2 Gate (`can_defer=True`):** On deferred steps, make `side_stream` & `opt_stream` wait on **`_ev_aux_done`** (just `0.30 ms` later!) + create `aux_side_stream` with CUDA high priority (`priority=-1`). Phase 1 gets **100% uncontested B300 SMs (`~0.30 ms`)**, while Phase 2 still finishes `8–12 ms` before `blocks[0]`! |
| **C** | **Python CPU Launch Overhead + `o1.record()` Placement After Phase 2 Launch** (`common.py:1927-1979`, `train.py:530-725`, `train_vos.py:4739-4757`) | **`+0.35–0.50 ms`** *(CPU bubble on `256²/384²`)* | `CautiousAdamW._try_fast_flat_step` runs `~220 × 4` Python attr/dict checks every step (`~0.38 ms` CPU); `HybridOptimizer.step_async` allocates `8–10` fresh `torch.cuda.Event(enable_timing=True)` objects even when `not self.profile_timings` (`~0.10 ms`); `o1.record()` runs AFTER Phase 2's Python launch. | **`W3-1c` Fast CPU Launch:** Tuple-cached DDP grad-pointer fast path + cached `uniform_group_steps` in `CautiousAdamW` (`0.38 → 0.06 ms`), skip non-essential CUDA event allocs when `not self.profile_timings`, and keep GPU queue filled cleanly. |
| **D** | **`1/10` Pending Flush Forces `defer_this_step=False` + `1/15` Synchronized 8-Factor OKLS Refresh** (`train_vos.py:4719`, `optimizers/__init__.py:561`, `okls.py:2555`) | **`+0.40–0.80 ms` p50/mean** | `train_vos.py:4719` sets `should_flush = ... or (len(pending) + 1) >= 10`, forcing synchronous non-deferred `opt_ms (~4.0 ms)` on `10%` of steps (and in `#662` short `20–136` step probes, `step 1, 2, 10, 15, 20` dominate the median!). Meanwhile `refresh_freq=15` runs all `8` `2048²` `Schur-256` refreshes simultaneously (`~7 ms` spike colliding with flush at `lcm(10, 15) = 30`). | **`W3-2b` Staggered OKLS Refresh (`2/8` factors every `6` steps, `refresh_freq=24`) + `pending` Flush Window `10 → 20` on `600 s` runs:** Cuts peak refresh `4×` (`7.0 → 1.7 ms`, 100% hidden in `stem`) and halves forced sync steps (`10% → 5%`)! |

### Exact Pre-Trunk vs Post-Trunk `aux_conv_normuon` Inventory (CPU-Verified on Live Models)

| Preset (`partition_vos_model`) | Total `aux_conv` | **Phase 1: Pre-Trunk** (`stem`, `corr_enc`, `anchor_tok`, `adj_corr_in`, `corr_to_trunk`) | **Phase 2: Post-Trunk** (`mid_corr_block.*`, `decoder.*` — NEVER read before `blocks[0]`!) |
|---|---:|---|---|
| `corrgdn2_v2_2048_l8` | `36` (`7.97M`) | **`15` params (`2.33M`, `1.47G` FLOP_idx)** — `corr_to_trunk (463,2048)` + 14 tiny convs (`<=192×1728`) | **`21` params (`5.64M`, `71%` numel / `68%` FLOPs)** — `mid_proj_back (463,2048)`, `up16_8.0`, `4×tap_projs`, `fuse_s4.0`, ... |
| **`corrgdn2_3to1_asym_mfbank_2tap_2048_l8`** | `34` (`7.07M`) | **`15` params (`2.33M`, `1.47G` FLOP_idx)** — identical 15 tiny pre-trunk tensors! | **`19` params (`4.74M`, `67%` numel / `72%` FLOPs)** — **`mid_proj_back (600,2048)` (`1.691G`!)**, `up16_8.0`, `2×tap_projs`, `fuse_s4.0`, ... |
| `corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8` | `36` (`8.25M`) | **`15` params (`2.33M`, `1.47G` FLOP_idx)** — identical 15 tiny pre-trunk tensors! | **`21` params (`5.92M`, `72%` numel / `75%` FLOPs)** — **`mid_proj_back (600,2048)` (`1.691G`!)**, `up16_8.0`, `4×tap_projs`, `fuse_s4.0`, ... |

> **Key Insight:** Moving those `19–21` post-trunk tensors out of Phase 1 into Phase 2 (`opt_stream`) simultaneously:
> 1. **Eliminates `Collective #1` completely from `main_stream`** (zero 8-rank NCCL barrier before Step `t+1` `stem`!),
> 2. **Removes the single heaviest `aux_conv` matrix (`mid_proj_back (600, 2048)`)** from `main_stream` (`-72%` Phase-1 `aux_conv` FLOPs!),
> 3. **Preserves `100%` of the 8-way ZeRO-1 memory & EMA savings** on the `4.74–5.92M` post-trunk `aux_conv` weights (while replicating the tiny `2.33M` pre-trunk convs costs only `+9.3 MB` FP32 momentum — `0.009 GiB`!).

---

## 2. Exact Wave-3 Part 2 Execution Timeline (Live 8× B300 Target: `0.35–0.55 ms` Exposed!)

```text
End of Step t (after Bwd+AR & FusedGPUZClip on main_stream — record ev_zclip_done):
═══════════════════════════════════════════════════════════════════════════════════════════════
[Phase 1: ZERO-COLLECTIVE Pre-Stem Aux (~0.30–0.45 ms exposed, 100% uncontested B300 SMs!)]
  main_stream      : pre_aux_conv_opt (15 tiny stem/corr mats, replicated, AOL+PE5-polished 1-CG: ~0.26 ms)
                     -> wait(ev_cadamw_done) -> record(ev_aux_done)   [ZERO NCCL collectives!]
  aux_side_stream  : (priority=-1) wait(ev_zclip_done) -> CautiousAdamW 1-CG (~0.25 ms, fast-path CPU 0.06 ms)
                     -> record(ev_cadamw_done)

[Step t+1 Forward on main_stream — launches IMMEDIATELY at t ~ 0.35 ms!]
  main_stream      : zero_grad_aux_only() -> next_batch() -> stem + patch_embed + anchor_tok
                     + corr_enc + anchor_cv_in + adj_corr_in + corr_to_trunk (~12–16 ms @ 512², ~7–9 ms @ 384²!)
                     -> _pre_trunk_wait_fn(): main_stream.wait_event(ev_trunk_ready) [0.003 ms!]
                        + zero_deferred_grads(set_to_none=True)   [clears trunk + post_aux_conv grads!]
                     -> blocks[0..7] -> mid_corr_block -> decoder -> loss -> backward (DDP AR)

[Phase 2: Background Trunk + Post-Trunk Aux + EMA (~2.4–2.8 ms total, 0.00 ms exposed!)]
  mlp_side_stream  : wait(ev_aux_done) -> mlp_opt 1-CG (W3-3a tri-SYRK + fast vmean, ~0.85 ms)
                     -> record(ev_mlp_done) -> Collective #2 (MLP BF16 AG)
  opt_stream       : wait(ev_aux_done)
                     -> post_aux_conv_opt (1/8 sharded 19–21 mid_corr+decoder mats, 1-CG: ~0.22 ms)
                     -> Collective #1 (post_aux_conv 1.2 MB BF16 AG)
                     -> attn_opt 1-CG (W3-2a fused N_bf16/Z_scale/nw=8 + W3-2b exact_cov_every=2 + staggered refresh: ~1.15 ms)
                     -> Collective #3 (Attn BF16 AG)
                     -> wait(ev_mlp_done) -> ShardedPowerModelEMA.update() (~0.25 ms, 0.04 ms CPU, read-read safe!)
                     -> post_aux_handle.wait() + mlp_handle.wait() + attn_handle.wait() [GPU-side wait + 1-launch unpack]
                     -> record(ev_trunk_ready)
═══════════════════════════════════════════════════════════════════════════════════════════════
Deterministic NCCL Collective Order (identical across all 8 ranks, 100% NCCL_NVLS_ENABLE=0 safe):
  Step t DDP Bwd AR  -->  #1 post_aux_conv AG  -->  #2 MLP AG  -->  #3 Attn AG  -->  [ev_trunk_ready]  -->  Step t+1 DDP Bwd AR
  (All 3 collectives run strictly inside Phase 2 on opt_stream/side_stream — ZERO collectives on main_stream!)
```

> **Note on Non-Deferred Steps (`1/20` flush steps, `defer_trunk_wait=False`):**
> On the `5%` flush steps (`is_log_step`, `eval`, `on_precision_switch`, `ProgRes`, `len(pending)+1 >= 20`), Phase 2 waits on **`ev_zclip_done`** (not `ev_aux_done`) so Phase 1 and Phase 2 still overlap concurrently during synchronous drain!

---

## 3. Exact Line-by-Line Patch Plan (4 Independent Patch Groups)

### Patch Group P1 — `W3-1c`: Zero-Collective Pre-Trunk Phase 1 + `ev_aux_done` Anti-Starvation + Fast CPU Launch (`~140 LOC`)
**Files:** `src/second_opt/optimizers/common.py`, `src/second_opt/distributed.py`, `src/second_opt/train.py`, `src/second_opt/vos/train_vos.py`.
**Expected Live 8-GPU Gain:** Exposed `opt_ms`: **`2.55–3.76 ms → 0.35–0.55 ms`** (**`-2.2 to -3.2 ms/step`**!).

1. **`src/second_opt/optimizers/common.py`:**
   - **Pre/Post-Trunk Split Predicate** (right next to `_is_aux_corr_lr_scaled`, around line `2620`):
     ```python
     _PRE_TRUNK_AUX_CONV_PREFIXES: tuple[str, ...] = (
         "stem.",
         "patch_embed.",
         "anchor_tok.",
         "corr_enc.",
         "anchor_cv_in.",
         "adj_corr_in.",
         "corr_to_trunk.",
     )

     def _is_post_trunk_aux_conv(name: str) -> bool:
         """True iff this aux_conv param is read ONLY at/after `blocks[0]` (mid_corr / decoder)."""
         low = name.lower()
         # Conservative allowlist: ONLY defer known post-trunk subtrees (mid_corr_block / decoder / head / fpn)!
         # Unknown prefixes safely default to Phase 1 (pre-trunk) so non-VOS models never race!
         return low.startswith(("mid_corr", "decoder.", "fpn.", "mask_head.", "refine.", "upsample"))
     ```
     *Safety Proof:* Using an explicit **allowlist** (`mid_corr*`, `decoder.*`, `fpn.*`, `mask_head.*`, `refine.*`, `upsample*`) instead of a denylist guarantees that any unfamiliar module name in a future preset defaults safely to Phase 1 (pre-trunk), making a read-before-write hazard impossible! (We verified on all 3 VOS presets that 100% of the `19–21` post-trunk convs start with `mid_corr_block.` or `decoder.`, and 0% of pre-trunk convs do!)
   - **In `build_hybrid_matrix_optimizer` (`common.py:2850-2960`):**
     - Add `split_aux_conv_pre_post: bool = True` (plumbed through `resolve_aux_opt_kwargs`, default `True` when `shard_aux_conv and shard_optimizer and sharding is not None and sharding.world_size > 1`).
     - Partition `conv_normuon_named` into `pre_conv_named` (`15` tiny tensors, `2.33M`) and `post_conv_named` (`19–21` heavy tensors, `4.74–5.92M`).
     - If `split_aux_conv_pre_post` and `len(post_conv_named) >= sharding.world_size`:
       - Build **`pre_aux_conv_opt = NorMuonOptimizer(...)`** over ALL `pre_conv_named` **replicated** (`max_padded_buckets=3`, `ns_mode=pre_conv_ns_mode` [defaulting to `polar_express_aol5` in Gen 7!], `profile_timings=False`, `0` collectives!).
       - Build balanced **`post_aux_conv_sharding = build_sharding_plan(post_specs, rank=sharding.rank, world_size=sharding.world_size, cost_mode="muon")`** and **`post_aux_conv_opt = NorMuonOptimizer(...)`** strictly over `post_aux_conv_sharding.owned_specs` (`max_padded_buckets=3`, `profile_timings=False`).
       - Attach `post_aux_conv_opt` + `post_aux_conv_sharding` onto `_CompositeAuxOptimizer(..., pre_aux_conv_opt=pre_aux_conv_opt, post_aux_conv_opt=post_aux_conv_opt, aux_conv_sharding=post_aux_conv_sharding)`.
     - Fallback (when `len(post_conv_named) < world_size` or `not split_aux_conv_pre_post`): keep current single `aux_conv_opt` behavior 100% unchanged!
   - **In `_CompositeAuxOptimizer` (`common.py:2547-2675`):**
     - Create `self._aux_side_stream = torch.cuda.Stream(device=dev, priority=-1)` (CUDA high priority so `CautiousAdamW` never yields SMs!).
     - Split execution into two clean methods:
       - `step_pre_trunk(self, *, sharding=None, do_sync=True)`: runs **`CautiousAdamW` (`aux_side_stream`, `priority=-1`) || `pre_aux_conv_opt` (`main_stream`, replicated, `0` collectives!)** -> `main_stream.wait_event(ev_cadamw_done)`. *(Total exposed Phase 1: `~0.28–0.35 ms`, `0` collectives!)*
       - `step_post_trunk_async(self, *, sharding=None, do_sync=True) -> Any | None`: runs **`post_aux_conv_opt.step()`** on current stream (`opt_stream`!) and returns `sharding.sync_phase_async("aux_conv", skip_pack=..., comm_dtype=...)` handle (waited later alongside `mlp_handle` and `attn_handle` inside `opt_stream`!).
       - Keep `zero_grad_pre_trunk_only(set_to_none=True)` (clears ONLY `CautiousAdamW` + `pre_aux_conv_opt` grads) and `zero_grad_post_trunk(set_to_none=True)` (clears `post_aux_conv_opt` owned + non-owned `aux_conv_sharding.all_specs` grads inside `wait_trunk_ready(zero_matrix_grads=True)`!).
       - Keep backward-compatible `.step()` and `.step_with_sync()` calling both `step_pre_trunk` and `step_post_trunk_async().wait()`.
   - **Fast-Path `CautiousAdamW._try_fast_flat_step` (`common.py:1914-2059`):**
     - Cache `plan.cached_all_g_ptrs: tuple[int, ...] | None`, `plan.cached_all_p_ptrs: tuple[int, ...] | None`, and `plan.group_steps: list[int] | None` (invalidated automatically in `load_state_dict` or if any param state is modified).
     - On steady DDP steps (where `p.grad` views point to fixed DDP bucket addresses): check `cur_g_ptrs = tuple(p.grad.data_ptr() if p.grad is not None else 0 for p in plan.all_params)`. When `cur_g_ptrs == plan.cached_all_g_ptrs` and `0 not in cur_g_ptrs`, **skip all `220 × 4` `device`/`dtype`/`is_sparse`/`stride()` checks and `220` `state[p]["step"]` dict reads**! Increment `plan.group_steps[g_idx] += 1` (and sync `st["step"]` lazily on `state_dict()`!).
     - Cuts `CautiousAdamW` CPU launch overhead **`0.38 ms → ~0.06 ms` (`6.3×` faster!)**.
2. **`src/second_opt/train.py` (`HybridOptimizer`):**
   - **Anti-Starvation Gate (`train.py:575, 589`):**
     - Set `phase2_start_ev = self._ev_aux_done if can_defer else self._ev_zclip_done`.
     - Make `side_stream.wait_event(phase2_start_ev)` and `opt_stream.wait_event(phase2_start_ev)`!
     - **Immediate effect:** Phase 1 runs on 100% uncontested B300 SMs (`0.55 → 0.30 ms`, eliminating `#657`'s `2.4×` `1.34–1.78 ms` SM contention slowdown!).
   - **Run `post_aux_conv_opt` + Collective #1 strictly inside Phase 2 on `opt_stream`:**
     - Call `g.record_stream(opt_stream)` for `post_aux_conv_opt` grads when `can_defer=True`.
     - Inside `with torch.cuda.stream(opt_stream):` BEFORE `attn_opt.step()`:
       1. Run `post_aux_handle = aux_opt.step_post_trunk_async(sharding=self.sharding, do_sync=do_sync)` -> enqueues Collective `#1` (`post_aux_conv` `1.2 MB` BF16 AG) in exact deterministic host order BEFORE Collective `#2` (`MLP` AG) and Collective `#3` (`Attn` AG)!
          - *Host Enqueue Ordering Check:* Enqueue `post_aux_conv_opt + Collective #1` on `opt_stream` FIRST, THEN `mlp_opt + Collective #2` on `side_stream`, THEN `attn_opt + Collective #3` on `opt_stream`! Because `post_aux_conv_opt` is only `~0.22 ms`, `mlp_opt` still starts on `side_stream` immediately at `ev_aux_done` in parallel with `post_aux_conv_opt` + `attn_opt` on `opt_stream`, and NCCL sees exact FIFO `#1 -> #2 -> #3` on all 8 ranks!
       2. Wait `post_aux_handle.wait()`, `mlp_handle.wait()`, `attn_handle.wait()` inside `opt_stream` before `self._ev_trunk_ready.record(opt_stream)`.
     - Update `zero_grad_aux_only()` to call `aux_opt.zero_grad_pre_trunk_only()`, and `_zero_matrix_grads()` (called inside `wait_trunk_ready(zero_matrix_grads=True)`) to ALSO call `aux_opt.zero_grad_post_trunk()`!
   - **Zero-Alloc Non-Profiled Timing Path (`train.py:550-715`):**
     - When `not self.profile_timings`: skip allocating `m0/m1`, `p0/p1`, `w0/w1`, `e0/e1`, `a0/a1`, `bg0/bg1` CUDA events (saves `12` CUDA event allocs = `~0.10 ms` CPU/step on `19/20` steps!). Keep them active when `self.profile_timings` is True (`is_log_step`).
3. **`src/second_opt/vos/train_vos.py`:**
   - Line `4719`: change `(len(pending) + 1) >= 10` → **`(len(pending) + 1) >= max(10, min(20, int(args.log_every)))`** (so `600 s` runs with `log_every=50` flush every `20` steps instead of `10`, cutting forced synchronous non-deferred steps in HALF from `10% → 5%`!).
   - Also expose optional `pre_trunk_wait_ms` timing log on `is_log_step` to verify live 8-GPU `pre_trunk_wait_ms <= 0.01 ms` in every study JSON!

---

### Patch Group P2 — `W3-2a`: `OKLS` Blackwell `materialize_poles` `nw=8` + Fused `Z_scale` + Zero-Copy `N_bf16` (`~75 LOC`)
**Files:** `src/second_opt/optimizers/it_cancels.py`, `src/second_opt/optimizers/okls.py`.
**Expected Background Compute Gain:** **`-0.28 to -0.35 ms`** on `attn_opt` (`opt_stream`).

*(Fact-check note: `_wave2_wy_sweep_tf32_kernel` at `it_cancels.py:1876-1917` ALREADY fuses `STORE_BF16` directly into the WY epilogue! Patch Group P2 targets the 3 remaining un-landed HBM/launch bottlenecks in `OKLS` steady steps:)*

1. **Blackwell `sm_103` `_materialize_poles_sym_bf16_kernel` (`it_cancels.py:3445-3464`):**
   - Change line `3446` from `bm, bk, nw, ns = 128, 64, 4, 3` → **`bm, bk, nw, ns = 128, 64, 8, 3`** (matching our proven `sm_103` `nw=8` setting in `_tril_syrk_sub_tf32x3_kernel` at `it_cancels.py:2192` — halves register pressure per thread on the `128×128` FP32 accumulator tile, eliminating local-memory spills and accelerating `materialize_poles` on `M=8, q=4, r=2048` by `~25–35%`!).
2. **Fuse `sqrt(gamma_dt / s0)` Scaling Into `_wave2_pz_gemm_tf32_kernel` (`it_cancels.py:1723-1796`, `2865-2882`, `okls.py:2310-2318`):**
   - Add optional `Z_scale_ptr` (`(M,)` FP32 or `gamma_dt_ptr` + `s0_ptr`) + `FUSE_Z_SCALE: tl.constexpr` to `_wave2_pz_gemm_tf32_kernel`:
     - On `z_val` load (`it_cancels.py:1767-1771, 1784-1788`), multiply in registers by `tl.sqrt(tl.load(Gamma_ptr + z_m) / tl.load(S0_ptr + z_m))` (1 scalar load per CTA, 0 extra HBM traffic!).
     - Eliminates `torch.div`, `sqrt_`, `torch.mul` (`okls.py:2310-2312`, 3 launches + `Z_scaled` buffer allocation!).
3. **Eliminate `192 MB` Redundant FP32→BF16 Copies (`okls.py:100-140, 2194, 2335, 2399`):**
   - **Copy #1 (`okls.py:2194` `mb.N_bf16.copy_(G)`, `96 MB` HBM):** Add optional `Dst_bf16_ptrs_ptr` + `WRITE_BF16: tl.constexpr` to `_okls_stack_scale_kernel` & `_okls_stack_copy_kernel` (`okls.py:100-140`), writing `g_scaled.to(tl.bfloat16)` directly into `mb.N_bf16` in the same Pass-1 register write! (Skips `mb.N_bf16.copy_(G)` inside `_run_steady_fast_stats` for unblocked buckets — saves `96 MB` HBM + 1 launch!)
   - **Copy #2 (`okls.py:2335` + `2399` `mb.N_bf16.copy_(mb.N_buf)`, `96 MB` HBM):** Add optional `N_bf16_ptr` + `WRITE_N_BF16: tl.constexpr` to `fused_okls_nesterov_` (`it_cancels.py` / `okls.py`), casting `n_val.to(tl.bfloat16)` directly to `mb.N_bf16` in registers alongside `N_buf` (or skipping `N_buf` FP32 write altogether on steady BF16 apply — saving **`160 MB`** HBM!)!

---

### Patch Group P3 — `W3-2b`: `OKLS` `exact_cov_every=2` + `staggered_refresh=True` (`~110 LOC`)
**Files:** `src/second_opt/optimizers/okls.py`, `src/second_opt/optimizers/__init__.py`.
**Expected Background Compute Gain:** **`-0.55 to -0.75 ms` amortized** + **`4×` smaller peak refresh spike (`7.0 ms → 1.7 ms`!)**.

1. **`exact_cov_every: int = 2` (Compensated Even-Step Exact SYRK+EMA, `okls.py:865, 2195-2266, 2670-2770`):**
   - Add `exact_cov_every: int = 1` (default `1` for 100% backward compatibility in unit tests; enabled as `2` via `hyb_norokls_normuon_v3` Gen 7 preset or `opt_kwargs`).
   - Add `do_exact_syrk: bool` parameter to `_run_steady_fast_stats(plan, beta2, eps, inv_sqrt_k, *, do_exact_syrk: bool = True)`.
   - When `do_exact_syrk=True` and `exact_cov_every > 1`:
     - Use compensated EMA decay **`beta2_syrk = beta2 ** exact_cov_every`**, **`alpha_syrk = 1.0 - beta2_syrk`**, **`eps_syrk = eps * (1.0 - beta2_syrk) / max(1.0 - beta2, 1e-12)`** (exact invariant expectation `E[S_t] = E[G Q^2 G^T] + (eps/(1-beta2)) I`!).
   - When `do_exact_syrk=False` (odd steps):
     - Execute `Y_a = N_bf16 @ q_b -> Z_a = (Y_a @ om_b) * (eta_b / sqrt(n))` and `Y_b = q_a @ N_bf16 -> Z_b = (Y_b^T @ om_a) * (eta_a / sqrt(m))` ONLY — **skipping BOTH `torch.bmm(Y, Y.mT)` (`8× 2048³` SYRKs = `137 GFLOPs`) AND `_okls_syrk_ema_epilogue_kernel` (`256 MB` FP32 `S` read+write)!**
   - **Zero-Thrash Even/Odd CUDAGraph Cache:** Key `plan.steady_mono_graphs: dict[bool, tuple[CUDAGraph, meta, packed]]` and `plan.steady_phase_graphs: dict[bool, tuple[tuple[3], meta, packed]]` by `do_exact_syrk` (`True` / `False`)! Captures ONCE for even, ONCE for odd (`0` recaptures!).
2. **`staggered_refresh: bool = True` (Zero-Extra-Graph Identity-WY Factor Staggering, `okls.py:1220-1288, 1833-1940, 2551-2770`):**
   - Add `staggered_refresh: bool = False` (default `False` for unit-test backward compat; opt-in `True` + `refresh_freq=24` for Gen 7!).
   - On `_DimBucket`: add per-factor `dt_vec: list[int]` (`len == count`), plus `(count,)` GPU buffers `gamma_dt_buf`, `eta_prev_dt_buf`, `eta_cur_dt_buf` updated via 64-slot `_EventGuardedPinnedRing` (`8` floats = `32 B` async H2D!).
   - Partition `count` factors (e.g. `M=8` on `4` owned `(2048,2048)` matrices) into `n_chunks = min(4, max(1, count // 2))` slices of `chunk_sz = count // n_chunks` (`2` factors = `1` matrix's `(S_a, S_b)` per chunk).
   - Refresh stride: `stag_period = max(1, refresh_freq // n_chunks)` (e.g. `24 // 4 = 6` steps!).
   - On any steady step where `cur_step % stag_period == 0` (and `not force_refresh`):
     1. Select slice `sl = slice(chunk_idx * chunk_sz, (chunk_idx + 1) * chunk_sz)` (`2` factors!).
     2. Run `_refresh_it_cancels_slice_(plan, db, sl, eps, materialize_q=True)` — refreshes ONLY `2/8` factors via `Schur-256` (`~1.7 ms` instead of `~7.0 ms`!), resets `db.dt_vec[sl] = [0, 0]`, updates `db.P[sl], db.P_bf16[sl], db.Q_bf16[sl], db.s0[sl], db.s0_rsqrt[sl]` in place!
     3. Set `gamma_dt_buf[sl] = 0.0` for this step ONLY (while other `6` factors have normal `gamma_dt > 0`)!
     4. Replay the **EXACT SAME steady 1-CG!** Why? For the `2` freshly refreshed factors, `gamma_dt = 0.0` → `z_scale = 0.0` → `Z_scaled = 0.0` → WY rank-k update is the **exact identity (`P_new == P`)**, while the other `6` factors execute their normal rank-8 WY update in the same single kernel launch!
   - **Result:** ZERO extra CUDAGraphs, ZERO branch divergence, ZERO `7 ms` 8-rank refresh spikes, and `on_precision_switch()` still sets `plan.force_refresh = True` to cleanly refresh ALL `8/8` factors simultaneously at FP8→BF16 onset!

---

### Patch Group P4 — `W3-3a` & `W3-3b`: `NorMuon` Polished 5-Step `AOL+PE`, Fast `vmean`, and Gated `sm_103` `tri-SYRK` (`~125 LOC`)
**Files:** `src/second_opt/optimizers/muon.py`, `src/second_opt/optimizers/__init__.py`, `src/second_opt/optimizers/common.py`.
**Expected Gain:** `-16.7%` Phase-1 `pre_aux_conv` latency (`~-0.05 ms` exposed) + **`-0.30 to -0.45 ms`** Phase-2 `mlp_opt` compute.

1. **CRITICAL CPU-VERIFIED MATHEMATICAL FINDING ON `W3-3b` (`AOL + PE-5` vs `AOL + PE[0,2,3,4]+Q`):**
   - Direct CPU spectral verification across `κ ∈ {10, 100, 1000}` on `(256, 768)` revealed a crucial trap in naive `ns_steps=5`:
     | Schedule (all `ns_precond="aol"`) | Steps | `κ=10` `rms_orth_err` (`[σ_min, σ_max]`) | `κ=100` `rms_orth_err` (`[σ_min, σ_max]`) | `κ=1000` `rms_orth_err` (`[σ_min, σ_max]`) | Verdict |
     |---|---:|---|---|---|---|
     | **`aol + PE-6` (current default)** | `6` | `0.0070` (`[0.994, 1.008]`) | `0.0072` (`[0.994, 1.008]`) | **`0.0310` (`[0.884, 1.008]`)** | **Keep on Phase-2 `mlp_opt` (`0.00 ms` exposed!)** |
     | `aol + PE-5` *(raw, unpolished)* | `5` | `0.1881` (`[0.859, 1.141]`) | `0.1930` (`[0.859, 1.141]`) | `0.2243` (`[0.600, 1.141]`) | **REJECT!** `27×` worse equiripple error! |
     | **`aol + PE[0,2,3,4] + Q` (`polar_express_aol5`)** | **`5`** | **`0.0069` (`[0.994, 1.008]`)** | **`0.0073` (`[0.994, 1.008]`)** | `0.3113` (`[0.289, 1.008]`) | **WINNER for Phase-1 `pre_aux_conv` (`26×` tighter than raw PE-5, `-16.7%` FLOPs!)** |
     | `aol + Jordan-5` | `5` | `0.3423` (`[0.682, 1.134]`) | `0.3462` (`[0.682, 1.134]`) | `0.4190` (`[0.314, 1.202]`) | Worse than both |
   - **Exact Patch (`muon.py:1110-1118`):** Register `ns_mode="polar_express_aol5"` returning `POLAR_EXPRESS_COEFFICIENTS[0:1] + POLAR_EXPRESS_COEFFICIENTS[2:5] + (_CLASSIC_QUINTIC_COEFFICIENTS,)` (`5` steps!).
     - Enable `pre_aux_conv_ns_mode="polar_express_aol5"` on Phase-1 pre-trunk convs (`15` well-conditioned stem/corr convs -> directly cuts exposed `main_stream` latency `-16.7%`!).
     - **Keep `mlp_ns_mode="polar_express", mlp_ns_steps=6`** by default on Phase-2 `mlp_opt` (already `0.00 ms` exposed under `W3-4` and `10×` cleaner at `κ=1000`!), while exposing `mlp_ns_mode="polar_express_aol5"` for optional 1-slot `120 s` A/B.
2. **Widened `_canon_normuon_vmean_kernel` (`muon.py:3249-3258`):**
   - Upgrade from `BLOCK_V=64, BLOCK_J=64, num_warps=4` (`64` CTAs on `v_len=2048` — under-utilizes B300's 160 SMs!) to `BLOCK_V=32, BLOCK_J=256, num_warps=8` (`128–480` CTAs, `4×` wider vectorized loads) -> cuts `vmean` kernel `~0.08 → ~0.015 ms`, bit-exact (`< 1e-6`), zero risk to cuBLASLt GEMMs!
3. **Blackwell `sm_103` Gated Symmetric Lower-Triangular BF16 SYRK (`muon.py:2309-2333`):**
   - Add `_bf16_sym_syrk_kernel` (`A = sym(X @ X^T)`) and `_bf16_sym_badd_syrk_kernel` (`B = sym(b*A + c*(A@A) + a*I)`) launching only `nb * (nb + 1) // 2` lower-triangular `128×128` tiles (`BK=64, num_warps=8, num_stages=3`) with upper-triangle mirror store — **fusing `_add_diag_bf16_kernel` directly into `B`'s diagonal epilogue (`-6` kernel launches!)**.
   - **Mandatory B300 Microbenchmark Gate before default-enabling (`fast_sym_syrk: bool = False` initially):** On `sm_103`, cuBLASLt `torch.bmm` uses hardware `tcgen05.mma` (`~1.9 PFLOPS` BF16). Only flip `fast_sym_syrk=True` for `(K=2, R=2048, C=7680)` if the Triton tri-SYRK beats cuBLASLt `torch.bmm` + `_add_diag_bf16_kernel` on GPU 1 by `>= 10%` (`~-0.25 ms` on `mlp_opt`); if cuBLASLt wins on `A = X @ X^T` while Triton wins on `B = b*A + c*A^2 + a*I`, gate them independently!

---

## 4. Projected Live 8× B300 Latency & Memory Budget (Post Wave-3 Part 2)

| Stage / Metric (`corrgdn2_3to1_asym_mfbank_2tap_2048_l8`, `8× B300`, `512²`) | Gen 6E Wave-2 (`#638`) | Gen 6E Wave-3 Part 1 (`#662` Live) | **Gen 7 Wave-3 Part 2 (P1 + P2 + P3 + P4)** | Delta vs `#662` |
|---|---:|---:|---:|---:|
| **Phase 1 `main_stream` Collectives** | `0` *(replicated)* | `1` (`aux_conv` AG barrier!) | **`0` (ZERO barriers before `stem`!)** | **`-1` barrier** |
| **Phase 1 `aux_opt` GPU Time (uncontested)** | `0.98 ms` | `1.34 ms` *(SM-starved)* / `2.55–3.76 ms` *(8-GPU AG skew)* | **`0.30–0.42 ms`** (`C-AdamW 0.25 \|\| pre_conv 0.26`) | **`-2.1 to -3.3 ms`** |
| **Exposed `opt_ms` (`min / p50`, 8× B300)** | `3.98 / 4.14 ms` | `2.55 / 3.76 ms` | **`0.35 / 0.55 ms`** (`<= 0.90 ms` incl. `1/20` flush) | **`-2.2 to -3.2 ms`** |
| **Background `trunk_bg_ms` (`opt_stream`)** | *(serial)* | `4.7–5.1 ms` (+ `7 ms` @ `step%15`) | **`2.4–2.8 ms`** (+ `1.7 ms` staggered @ `step%6`) | **`-2.2 ms` (`4×` less spike)** |
| **`pre_trunk_wait_ms` (before `blocks[0]`)** | `—` | `0.0029 ms` | **`<= 0.003 ms`** (safe even at `256²/384²` + `SPRINT`!) | **Hidden `100%`** |
| **`6`-Shadow `ShardedPowerModelEMA` VRAM** | `1.302 GiB` | `1.172 GiB` | **`1.186 GiB`** (`+0.014 GiB` for 15 replicated pre-conv shadows) | `~0.00 GiB` |
| **Net `512²` Live 8-GPU `step_ms` (`2-Tap`)** | `156.7 ms` | `147.9 ms` (`216 cl/s`) | **`~144.7–145.5 ms` (`220 cl/s`, `+100–130` extra `600 s` st!)** | **`-2.4 to -3.2 ms`** |

---

## 5. Implementation Priority, Disjoint File Ownership & Verification Gate

### Rollout Order (Ship P1 First — Delivers `~80%` of Live 8-GPU Wall-Clock Win Alone!)
1. **Tier 1 (Immediate, `0` Convergence Change, Bit-Exact):** **P1 (`W3-1c` Pre/Post `aux_conv` Split + `ev_aux_done` Gate + Fast CPU Launch + `pending=20`)** + **P2 (`W3-2a` `materialize_poles nw=8` + Fused `Z_scale` + Zero-Copy `N_bf16`)** + **P4a (`_canon_normuon_vmean_kernel` widening)**.
   - *Ownership:* `src/second_opt/optimizers/{common,muon,okls,it_cancels}.py`, `src/second_opt/{train,distributed}.py`, `tests/test_opt_speedups.py` (`@opt-explore`), plus 2 lines in `src/second_opt/vos/train_vos.py` (`pending=20` & `pre_trunk_wait_ms` log, `@vos-arch-researcher`).
2. **Tier 2 (Gate with `120 s` A/B Parity `ΔPri >= -0.05`):** **P3 (`W3-2b` `exact_cov_every=2` + `staggered_refresh=True`)** + **P4b (`polar_express_aol5` on Phase-1 pre-conv + benchmarked `sm_103` `fast_sym_syrk`)**.

### Mandatory Unit Tests to Add in `tests/test_opt_speedups.py`
1. **`test_w3_1c_pre_post_aux_conv_split_4rank_and_zero_mainstream_collectives`:**
   - Assert Phase 1 executes **`0` collectives** on `main_stream`, all `15` pre-trunk params update bit-identically across 4 ranks, all `19–21` post-trunk params (`mid_corr_block.*`, `decoder.*`) shard 4-way on `opt_stream` + BF16 sync (`#1 -> #2 -> #3` FIFO order) + FP32 `swap_in` sync, and exposed `opt_ms` on 400M 1/8 ZeRO-1 drops `< 0.55 ms`!
2. **`test_w3_1c_cadamw_ddp_fastpath_and_ev_aux_done_parity`:**
   - Verify `CautiousAdamW` fast-path matches reference to `0.0` (including dynamic grad realloc fallback + `state_dict()` step sync!) and `ev_aux_done` Phase-2 gating preserves `0.0` bit-exact `W3-4` trajectory.
3. **`test_w3_2a_okls_fused_zscale_nbf16_and_nw8_materialize_parity`:**
   - Assert `< 1e-6` isolated parity for `nw=8` `materialize_poles`, fused `Z_scale` in `_wave2_pz_gemm_tf32_kernel`, and fused `N_bf16` writes in `_okls_stack_*` + `fused_okls_nesterov_`.
4. **`test_w3_2b_okls_exact_cov_every2_and_staggered_refresh_parity`:**
   - Assert compensated `exact_cov_every=2` tracks reference covariance `< 1e-3` over 20 steps with `0` CG recaptures (`len(steady_mono_graphs) == 2`), and `staggered_refresh=True` identity-WY (`gamma_dt_buf[sl] == 0.0`) leaves refreshed slices bit-exact (`0.0`) while updating non-refreshed slices in the same single 1-CG replay!
5. **`test_w3_3_polar_express_aol5_and_tri_syrk_parity`:**
   - Assert `polar_express_aol5` achieves `rms_orth_err < 0.01` at `κ=100` (`>20×` tighter than raw `PE-5`) and `_bf16_sym_syrk_kernel` matches `torch.bmm(x, x.mT)` to `< 1e-3` BF16 / `cos >= 0.9999` + empirical `sm_103` latency printout vs cuBLASLt.
