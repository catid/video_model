# Astra 6.2 (`gpt-6.2-astra`, `xhigh`) Blind Gate A Design & Optimization Review

**Reviewer:** `@astra-bug-hunter` (`codex exec -m gpt-6.2-astra -c model_reasoning_effort="xhigh" --sandbox read-only --ephemeral`, CPU-only `CUDA_VISIBLE_DEVICES=""`, 100% blind — zero peer review docs read, zero repository code edited).  
**Reviewed Documents:**
- **Part 1 (`352,523` Astra 6.2 tokens):** [gen11_s19_and_sub90ms_speedup_plan.md](file:///home/catid/second/docs/gen11_s19_and_sub90ms_speedup_plan.md)
- **Part 2 (`182,674` Astra 6.2 tokens):** [attnres_vos_arch_spec.md](file:///home/catid/second/docs/attnres_vos_arch_spec.md) & [attnres_blackwell_kernel_design.md](file:///home/catid/second/docs/attnres_blackwell_kernel_design.md) cross-checked against verbatim `.cache/attnres_src/` (`arXiv:2603.15031`) and live `src/second_opt/`.
- **Part 3 (`343,201` Astra 6.2 tokens):** [b300_power_utilization_profile.md](file:///home/catid/second/docs/b300_power_utilization_profile.md) & [profile_b300_power.py](file:///home/catid/second/results_vos/profile_b300_power.py) cross-checked against live `src/second_opt/vos/` & saved Gen 10B summaries.

---

## Executive Verdict

| Document / Scope | Verdict | `P0` | `P1` | `P2` | Immediate Blockers |
|---|---|---:|---:|---:|---|
| [gen11_s19_and_sub90ms_speedup_plan.md](file:///home/catid/second/docs/gen11_s19_and_sub90ms_speedup_plan.md) | **Revise** | **3** | **8** | **2** | `A01` (ZeRO-1 FP32→NVFP4 parity + misattributed flagship cast), `A02` (`K=3` `fuse_s4` hoist breaks `s4_prompt_skip`), `A03` (`GN(16,48)` `C_PAD=64` 3-ch/group corruption). |
| [attnres_vos_arch_spec.md](file:///home/catid/second/docs/attnres_vos_arch_spec.md) & [attnres_blackwell_kernel_design.md](file:///home/catid/second/docs/attnres_blackwell_kernel_design.md) | **Revise** | **2** | **8** | **3** | `AR-P0-1` (`r^3 s / D` → MUST be `r^2 s / D`; fails FP64 `gradcheck`), `AR-P0-2` (incompatible slab vs functional/deferred autograd ownership). |
| [b300_power_utilization_profile.md](file:///home/catid/second/docs/b300_power_utilization_profile.md) & [profile_b300_power.py](file:///home/catid/second/results_vos/profile_b300_power.py) | **Revise / A/B-Gate** | **4** | **9** | **2** | `PWR-P0-1` (unsafe mid-run `loader.batch_size` mutation), `PWR-P0-2` (`K=3 + T=16` drops multi-obj fields & causes rank-divergent `use_mo_step`), `PWR-P0-3` (harness real-data shape/fallback/numerator mismatch), `PWR-P0-4` ("pure NVFP4" ceiling actually ran BF16 `VOSMLP(2048,5504)`). |
| **Combined Gate A (All 4/4 Docs)** | **Complete** | **9** | **25** | **7** | All `P0`s verified with exact `file:line` & CPU proofs; AttnRes (`#1087`) & Hyena/NVFP4/PatchEmbed fixes already incorporating Parts 1–2! |

---

## Part 1 — Review of `docs/gen11_s19_and_sub90ms_speedup_plan.md`

### 1.1 `P0` Implementation Blockers

1. **`[A01 · P0]` (§3.6 / Rank 9) Direct `FP32→NVFP4` master-weight quant breaks ZeRO-1 rank parity AND misattributes flagship HBM casts.**
   - **Live Code:** [common.py:4253](file:///home/catid/second/src/second_opt/optimizers/common.py#L4253), [distributed.py:480](file:///home/catid/second/src/second_opt/distributed.py#L480), [nvfp4_mlp.py:675, 716, 1709, 2728, 3007](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L2728), [fp8_fused.py:50](file:///home/catid/second/src/second_opt/vos/fp8_fused.py#L50), [fp8_linear.py:233](file:///home/catid/second/src/second_opt/vos/fp8_linear.py#L233).
   - **Proof:** ZeRO-1 writes FP32 `p_new` on the owner and skips owner unpack (`distributed.py:480`), so after step 0 the owner holds `w` while 7 peers hold `float32(bf16(w))`. At fixed scale, `1.251` vs `1.25` cross the E2M1 `> 1.25` threshold (`nvfp4_mlp.py:675`). Moreover, the active fused MLP disables autocast (`nvfp4_mlp.py:2728`) before weight quantization, so `_resolve_cuda_compute_dtype` returns FP32 and `nvfp4_mlp.py:1689` makes **0** BF16 copies (`0.890 ms` is an unattributed aggregate `aten::to` bucket; even hypothetically, `14 × 2048×7680` is `840 MiB` read + `420 MiB` write, not `631/315 MB`). Worse: the cold/exact amax kernel (`nvfp4_mlp.py:716`) ALREADY reads unrounded FP32, creating a live owner-vs-peer parity exposure after update/reset.
   - **Required Fix:** Define BF16-rounded weights as the logical operand on the BF16-gather path and round FP32 weights to BF16 **in registers before every amax, scale, RHT, row, and column quantization** (matching `fp8_linear.py:233`), or opt into FP32 all-gather (`2×` comm). **Credit Rank 9 = `0 ms`.**

2. **`[A02 · P0]` (§3.8 / Rank 12a) Hoisting `fuse_s4.conv_skip(f_s4)` breaks `K=3` `s4_prompt_skip`.**
   - **Live Code:** [models.py:8874, 8921, 10996-11012, 18713](file:///home/catid/second/src/second_opt/vos/models.py#L10996).
   - **Proof:** `fuse_s4` does not consume raw `f_s4`; `models.py:10996-10997` passes object-specific `f_s4_eff = self.s4_prompt_skip(f_s4_eff, pm_bk, BK, T)` (`f_s4 + aff_fuse(aff_k)`). Zero initialization hides the break at step 0 while deleting the skip-path gradient.
   - **Required Fix:** Hoist ONLY `sim_proj` + per-pixel normalization over `B*T`, retain per-object affinity and `conv_skip`, sum gradients across consuming slots, and test with nonzero affinity weights.

3. **`[A03 · P0]` (§§3.2.1/3.2.3 / Ranks 2 & 7) `C_PAD=64` + `c_offs < 48` corrupts `GN(16, 48)` (`3` channels/group, NOT `4`).**
   - **Live Code:** [models.py:6917](file:///home/catid/second/src/second_opt/vos/models.py#L6917), `s19_2tap_vosloss_fast.py:2525, 2736`, `s17_stem_gdn2_640_fast.py:878`.
   - **Proof:** `GN(16, 48)` has `48 / 16 = 3` channels per group. In a 4-lane per-group tile for group 0, lane 3 addresses real channel `3` (group 1!), so global `c_offs < 48` leaks channel 3 into group 0. In a flat 64-lane tile, lanes `48..63` index OOB groups `16..21` and write into the next pixel/partial (`stride=48`), and `s19`'s floor-div grid launches `0` blocks if `BLOCK=64, C=48`.
   - **Required Fix:** Use logical stride `C=48`, `group = c // 3`, group-local `lane < 3`, divisor `3*H*W`, mask shifted values *after* anchor subtraction, mask all group metadata/affine/`dx`/`dw`/`db`/partial stores, and use ceil-div grids. For `P2b` `stem.s2_in` (`3→64 s=2`), implement dedicated stride-2 / 6-byte-stride indexing and wgrad/dgrad fallbacks.

### 1.2 `P1` & `P2` Risks and Accounting Corrections

- **`[A04 · P1]` (§3.8 / Rank 12b):** Only pre-normalized features, score logits, and unmasked normalizers are shared across `K`; foreground LSE, argmax indices, masked flow, and criterion-side `BwdWarp` target masks are object-specific (`corr_kernels.py:8483, 8642`, `loss_kernels_q4.py:12715`). Share score tiles per stage, keep per-object stats, and sum all Q/K/temperature/dustbin grads.
- **`[A05 · P1]` (§3.2.1 / Rank 2):** `S19` `STORE_DZ` rounds `dz` to BF16 *before* `ds/db` reductions conditional on `need_dx` (changing `dw`/`db` vs native FP32 `dz` at `fused_gn_gelu.py:520`). Constant-group `dx = 0` also requires uniform `γ·dz`, not `div_rn` alone. Keep FP32 `dz` for exact parity (`384 MiB` at `K=1` / `1.125 GiB` at `K=3`) and gate BF16 scratch separately.
- **`[A06 · P1]` (§3.1 / Rank 1):** `S19-P1` sibling handles 1 mask only and fuses `x+pm+emb` in FP32 (`1.0078125` vs `1.0` for `x=1, pm=emb=2^-8` vs live two BF16 adds at `models.py:7668`). Live `PromptPatchEmbed` has union masks, optional max proj, FP32 ID terms, `tanh(gamma)`, and `rgb_proj` bias vs bias-free `prompt_proj`. Match patch order to weight view and verify DDP bucket strides.
- **`[A07 · P1]` (§§2/3.4.1 / Rank 6):** Plan targets legacy fallback corr ops (`v2`), whereas flagship runs **Q2** (`corr_kernels.py:9036` — already split-C `128+64`, `64×64` dQ, `32×64` T-split dK, TMA) and **fast `BwdWarp`** (`corr_kernels.py:3378, 3426`). Rebaseline against Q2/fast; the claimed `76–242` live spills are unmeasured on Q2.
- **`[A08 · P1]` (§3.5 / Rank 8):** Both proposed attention fusions cross real autograd/scaling boundaries (`attention_3d.py:2181, 4880, 4975, 6284`, `nvfp4_qkv.py:4270, 5547`). Preserve BF16 rounding point, `dWo`, S15 cold/seeded `dO` & `dS` ring, external K/V grad add, and 4-byte scalar alignment. (`512²` BF16 `dO` body is `128 MiB/block`, not `64 MB`.)
- **`[A09 · P1]` (§3.3 / Ranks 5 & 11):** `S18` H4 reassociates the 9-tap stencil and grows Split-W FP32 partials `6.75 → 54 MiB/call`; `S17-P2` (`640²` `-10.6 ms`) rounds FFT twiddles/Toeplitz to BF16 (`s17:1052, 1133`) — NOT `0.00 pp` lossless. Separate pure scheduling/activation-save wins from precision changes.
- **`[A10 · P1]` (§§3.7–3.8 / Rank 10):** `G7` (`K=3`) **already runs `multi_obj_q4`** (`summary.json:437`, `train_vos.py:8267`). Remove the `-0.80..-1.60 ms` G7 backend-switch credit.
- **`[A11 · P1]` (§§2.1/5.2):** `S19` `CompiledKernel.run` GN key omits `device` (`s19:2742`), cached handles still run under CUDA-graph capture (`s19:180`), and local TMA allocator (`corr_kernels.py:6500`) ignores `align` & `stream`.
- **`[A12 · P2]` (§3.4.2 / Rank 3):** The 9 measured `128 MiB` copies (`4+2+3`) have distinct causes; prefix slice `[B, R+L, D] → [B*L, D]` cannot be a contiguous view when `B > 1, R > 0`.
- **`[A13 · P2]` (§5):** Cosine `= 1.0` misses a `2×` gradient scale bug; FP64 gradcheck can bypass Triton; Wave B lanes 1 & 3 both edit `hyena_nd.py`.
- **8-GPU Accounting:** §1.2 sums `97.56 ms` from a 1-GPU unsharded profile (misattributing `it_cancels._materialize_poles_sym_bf16_kernel` to Hyena and double-counting `AnchorBwdWarp` bwd), and applying `85–90%` to summed 1-GPU savings ignores NCCL all-reduce masking (`0 ms` wall gain when hidden under AR).

### 1.3 `[OPTIMIZATION OPPORTUNITY]` — Ranked B300 Throughput & Power Levers (`233 GiB` Free HBM3e)

1. **`mbs=8/12/16` Sweep — WATCH THE HIDDEN HYENA FFT CACHE CLIFF AT `mbs >= 12` (`hyena_nd.py:3921`)!**
   - `do_cache_w3 = bool(save_cache and (N_frames * 64 * 32) <= 320_000_000)`. At `512² T=8`: `B=4` = `134.2M`, `B=8` = `268.4M`, **`B=12` = `402.7M` (CACHE OFF!)**, **`B=16` = `536.9M` (CACHE OFF!)**. Raising the cap costs only `~3.09 GiB` (`B=12`) / `4.13 GiB` (`B=16`) across 2 H blocks. Test `mbs=8` first (break-even `198.96 ms` G1 / `269.66 ms` G7, linear VRAM `~70.8 / 91.2 GiB`).
2. **Save active Hyena `qs/ks/vs` intermediates (`hyena_nd.py:7138, 7226, 7565`):** `grad_checkpoint` is already `False`, so Hyena's explicit backward reconstruction is the cleanest active recompute to eliminate (`+0.75 GiB` at `512² B4 T8`, `0` arithmetic change).
3. **Measure trunk launch gaps & build replay-safe CUDA graphs:** Account for host SR seed advancement (`nvfp4_mlp.py:202`), stage ring resets, static prefetch addresses, DDP/ZClip hooks, and pre-trunk optimizer wait (`train_vos.py:8695`).
4. **Profile exposed DDP bucket tail & flush/refresh sync:** Keep `NCCL_NVLS_ENABLE=0` (host CUDA error 401 recorded at `distributed.py:176`), measure last exposed collective on slowest rank, and note `opt_sync` is `1.895 ms p50` (45 samples) with pending-flush `.item()` syncs (`train_vos.py:9392`).
5. **Batch `K=3` reductions around genuinely shared inputs:** Share `sim_proj` (`384 MiB` repeated `f_s4` avoided) and compare streaming vs cached FP32 score matrices (`128 MiB/stage` at `512²`).

---

## Part 2 — Review of `docs/attnres_vos_arch_spec.md` & `docs/attnres_blackwell_kernel_design.md`

### 2.1 Variant Verdicts

| Variant | Verdict | Deciding Evidence |
|---|---|---|
| Block `N=4, S=4` | **Revise** | Recurrence passes FP64 verification, but `VOSModelConfig` cannot select `N=4`, and §1.1 latency budget omits real operator-graph traffic. |
| Block `N=8, S=2` | **Revise** | Source/query schedule is sound, but printed kernel backward fails `gradcheck` (`r^3` bug) and autograd ownership for one-pass gather is unspecified. |
| Full `N=16, S=1` | **Revise** | Individual sub-layer deltas match `arXiv:2603.15031`, but `S_sched=4` with a single summed partial changed FP64 output by **`0.268246`**; requires multi-source local merges (`L' = logaddexp(L, s)`) or `S_sched=2`. |
| Dual-Tap `dual_all` | **Revise** | Live decoder breaks step-0 `w_tap0 = w_tap1 = 0` symmetry (`grad norms 56.69 vs 194.75`), but `0.73 ms` prices `tap_only` (not `dual_all` trunk), and the optional recycle pass (`models.py:20483`) breaks if `tap0` is deferred. |

### 2.2 `P0` Implementation Blockers

1. **`[AR-P0-1]` Printed kernel backward uses `r^3 s / D` instead of `r^2 s / D`, failing FP64 `gradcheck`.**
   - **Locations:** [attnres_blackwell_kernel_design.md:85, 99, 100, 166](file:///home/catid/second/docs/attnres_blackwell_kernel_design.md#L85) (vs correct equation in [attnres_vos_arch_spec.md:70](file:///home/catid/second/docs/attnres_vos_arch_spec.md#L70)).
   - **Proof:** With $r=(v^\top v/D+\epsilon)^{-1/2}$ and $s=r\,w^\top v$, $\nabla_v s = r w - \frac{r^3}{D}(w^\top v)v = r w - \frac{r^2}{D}s\,v$. Substituting $r^3 s$ gave FP64 max abs errors **`0.2579` (`dV`)** and **`0.1432` (`dP`)** at $\epsilon=10^{-6}$ (and failed `gradcheck` at both $\epsilon=10^{-6}$ and $\epsilon=1$; hidden at step 0 by `W=0`). Changing `r^3 s → r^2 s` passed FP64 `gradcheck` with max error **`1.776e-15`**.
   - **Required Fix:** Replace `r_p^3 * ds_p * s_p` and `r_k^3 * ds * s` with `r_p^2 * ds_p * s_p` and `r_k^2 * ds * s` everywhere a normalized logit `s` is used.

2. **`[AR-P0-2]` Incompatible autograd ownership across `commit`, `gather`, `merge`, and deferred one-pass `source_gather_bwd`.**
   - **Locations:** [attnres_vos_arch_spec.md:285](file:///home/catid/second/docs/attnres_vos_arch_spec.md#L285), [attnres_blackwell_kernel_design.md:114, 194](file:///home/catid/second/docs/attnres_blackwell_kernel_design.md#L114).
   - **Proof:** Indexed slab writes (`V_slab[k] = b_k`) trigger PyTorch backward version-counter crashes (reproduced on CPU). Conversely, the kernel spec's functional `commit` precomputes `S`, while `gather` both consumes `S` AND attempts to compute key VJPs / defer `[M, D]` adjoints across unrelated autograd nodes—something standard per-op `register_autograd` cannot do without either dropping `dS` (losing history key/query grads), double-counting key VJPs, or materializing per-gather `[M, D]` return edges.
   - **Required Fix:** Publish ONE explicit VJP ownership contract (verified via CPU FP64 `gradcheck` + fullgraph AOTAutograd to **`2.665e-15`**):
     - `commit(a, c, W) → (b, r, S)` owns `G = dS`: returns `dW_q = sum_m G_{qm} r_m b_m` and adds `r sum_q G_q w_q - (r^2/D) sum_q G_q s_q b` onto incoming `gb` for both addends;
     - `gather(b..., S...) → (h1, L1)` returns value adjoint `sum_q alpha_{qk} dh1_q` to `b_k` and `dS_{qk} = alpha_{qk}(dh1_q · b_k - D1_q + dL1_q)` to `commit`;
     - `merge(h1, L1, p, w) → h` returns `dh1, dL1, dp, dw_p`.
     - Implement functional per-gather VJPs first, or explicitly define a topological gradient-carry spine / tape boundary for deferred one-pass gather. Never alias input to output inside a `custom_op`.

### 2.3 `P1` & `P2` Design Risks

- **`[AR-P1-1]` Full scheduling (`S_sched=4`), `K=1` singleton history, query-index rule, and `N=4` config:**
  - In Full `S_sched=4`, queries have `0, 1, 2, 3` distinct local predecessors; collapsing them into one partial gave FP64 output error **`0.268246`**. Carry updated `L' = logaddexp(L, s)` across sequential local merges (or use `S_sched=2`).
  - Block 0 MLP has `K=1` (`B_0` only) + partial `f_0` — **missing from `K=2..18` specializations** (`attnres_blackwell_kernel_design.md:117`), and still needs Phase-1 logit `L_1 = s_{q,0}`!
  - `q > k` is NOT a valid eligibility rule (in Full, `f_0` is slot `k=1` read by query row `q=0`). Publish an explicit source-to-query incidence table and add a selectable `N=4` config field (`attnres_vos_arch_spec.md:316`).
- **`[AR-P1-2]` Missing MLP consumer API & heterogeneous QKV contracts:**
  - `nvfp4_mlp.py:2985` has no `fused_rmsnorm_nvfp4_relu2_mlp` and `fused_add_rmsnorm_nvfp4_relu2_mlp` crashes on `residual=None` (`residual.dtype`). Integrate into Wave-6 Stage 1/2 (`x_sum`, `rstd`, global scales at `nvfp4_mlp.py:2057, 2120`) — returning `normed_h` to a separate quantizer adds **`+268 MB/site`** (`+0.0395 ms`) or double-normalizes! Preserve distinct G/H/A QKV, asymmetric-KV (`nvfp4_qkv.py:4912`), `v0` blending, and BF16 cooldown contracts.
- **`[AR-P1-3]` Three FP32/BF16 numerical bugs in Kernel 3/4/5 specs (`attnres_blackwell_kernel_design.md:154, 163, 196`):**
  1. **Sigmoid saturation kills history grad:** Kernel 3 saves only `alpha_p, r_p, s_p` (not `one_m_a` or `L_1`). At `Δ = +20`, FP32 `sigmoid(+20) = 1.0` while `sigmoid(-20) = 2.061e-9`; computing `1 - alpha_p` gives **`0.0`**, erasing the entire history gradient! **Fix:** save both `alpha_p` and `one_m_a` (or `L_1`).
  2. **BF16 `h^1` breaks `D^1` centering:** Using stored BF16 `h^1` in `D^1 = dh^1 · h^1` gave center error **`0.0145371`** and `sum_k ds_k = -0.0145363` instead of `0`. Compute `D^1 = sum_k alpha_k (dh^1 · b_k)` in FP32 (or explicitly budget/gate the BF16 approximation).
  3. **Missing outer consumer `rstd`:** The literal shorthand `wdy - xhat * c` (`L163`) omits `rstd_h` (FP64 VJP error **`0.9623`**; live `fp8_fused.py:409` includes `rstd`).
- **`[AR-P1-4]` Roofline & saved-memory accounting mismatch:**
  - Independent logical HBM ledger (BF16, `134.2 MB/slab`): `tap_only` (10 src) = `12 / 40` slabs (`1.61 / 5.37 GB`), `Block N=4` = `75 / 132` (`10.07 / 17.72 GB`), `Block N=8` = `97 / 160` (`13.02 / 21.48 GB`), `Full S_sched=4` = `147 / 312` (`19.73 / 41.88 GB`) — much higher than §1.1's `15/22`, `20–24/46–54`, `48/96`, `69/143`. Also `0.73 ms` prices `tap_only`, NOT `dual_all`; `2.25 MiB` is 1 source's 18 queries (all packed weights = `14.16–24.64 MB`); `Option P1` copy credit (`1.33 ms`) is unverified (`0 ms` credited).
- **`[AR-P1-5]` Resource, side-stream, and capture gaps:**
  - FP32 `W[18, 2048]` is **`144 KiB`** (spec's `72 KiB` assumed 2-byte weights); `F.linear(BF16, FP32)` rejects mixed dtypes outside autocast. Eighteen `[296, 2048]` FP32 `dw` partials occupy `41.6 MiB` if live together. Splitting `i >= 1` onto a side stream forfeits single shared history read unless `i=0` is independently supplied; add explicit `record_stream` / fence / capture-branch-rejoin contracts.
- **`[AR-P1-6]` Dual-Tap + optional recycle pass incompatibility (`models.py:20483`):**
  - Live decoder breaks step-0 `w_tap0 = w_tap1 = 0` symmetry immediately (`grad norms 56.69 vs 194.75`, max diff `66.10`). However, the optional recycle pass (`models.py:20483`) starts from `taps_so_far`, reruns only late blocks, and appends `tap1` — if `dual_all` defers `tap0`, the recycle pass feeds only 1 tap to `tap_fuse`! Replay history to produce both taps or exclude that composition.
- **`[AR-P1-7]` MXFP8 history slab (`L237`) lacks consistent key/value/STE/swizzle contract:**
  - Computing logits from raw BF16 `b` while differentiating the key Jacobian with dequantized `b_hat` is algebraically inconsistent, and `fp8_linear.py:278` uses blocked E8M0 swizzled scales that a custom gather must decode.
- **`[AR-P1-8]` Step-0 `w=0` activation & optimizer-trajectory claims over-stated:**
  - `RMSNorm_eps(x/n)` scales effective epsilon by `n^2` (`0.0995` vs `0.7071` at `x=1e-3, n=10, eps=1e-6`), and unnormalized `tap0` drops by `1/n` entering bare `tap_projs[0]` (`models.py:10834`). Parameter-free keys vs learnable `gamma` match on step 1 (`diff=0`) then diverge in `CautiousAdamW` (`aux_norms` disables cautious masking: `1.78e-6`, `5.63e-6` on steps 2–3).
- **`[AR-P2-1]`** Packed `attn_res.queries` (`147 KB`) can participate in DDP with zero rows; `_apply` retags metadata, but `.bfloat16()` still casts queries to BF16 (normal trainer uses `.to(ctx.device)` only); `grad_accum > 1` disables `static_graph`.
- **`[AR-P2-2]`** Preserve paper citation scopes (`1.25×` is fitted Block compute; `5.5d vs 34d` is inference; trainer `_gb` logs GiB; SlimB = `398,452,046` params).
- **`[AR-P2-3]`** Optional 12-layer probe (`D=1664`, `attnres_vos_arch_spec.md:339`) crashes with `ValueError: d_model=1664 must be divisible by kernel_groups=256` (`hyena_nd.py:11129`). Verified clean config: `D=1664, d_ff=6400, kernel_groups=128` (`3×HGAA` = `400,020,007` params, `72` matrices, `[9]*8` ZeRO-1).

### 2.4 CPU FP64 Mathematical Verification Table (`seed=731`, `Q=2, K=3, M=2, D=4`)

| Case | Forward max abs / rel | Corrected BWD max abs / rel | Gradcheck |
|---|---:|---:|---|
| Random, $\epsilon=10^{-6}$ | `4.441e-16 / 6.258e-16` | `1.776e-15 / 1.084e-14` | **PASS** |
| Random, $\epsilon=1$ | `1.110e-16 / 3.810e-14` | `1.776e-15 / 2.588e-14` | **PASS** |
| `W=0` | `5.551e-17 / 2.379e-15` | `1.776e-15 / 2.135e-15` | **PASS** |
| Exact-zero history source (`r=1000`, `J=1000·I`) | `1.110e-16 / 2.883e-16` | `7.128e-13 / 1.084e-12` | **PASS** |
| History scaled `1e-8` | `5.551e-17 / 2.037e-16` | `8.598e-13 / 3.742e-13` | **PASS** |
| Present `p=0` | `5.551e-16 / 8.406e-16` | `2.402e-12 / 5.779e-13` | **PASS** |
| `p=None` (3 sources) / `B0`-only (`p=None` & `+p`) | `<= 3.331e-16` | `<= 2.442e-15` | **PASS** |
| Whole-depth 16-sublayer (`Block S=2,4`, `Full S_sched=1,2,4`) | `<= 3.886e-16` | `<= 3.109e-15` | **PASS** |
| **Printed `r^3 s` (as written in kernel spec)**, $\epsilon=10^{-6}$ | Same fwd | **`dV 0.2579`, `dP 0.1432`** | **FAIL** |

### 2.5 Verified Solid Parts of Both Designs

- **Paper fidelity:** `Full` (`v_0 = h_1`, `v_i = f_i(h_i)`), `Block` (committed block sums + evolving partial after sub-layer 0), RMSNorm on keys only, raw values, and no `1/sqrt(D)` logit scaling match `arXiv:2603.15031` (`3-attnres.tex:24, 53`, `figures/code.tex:26`).
- **`Option P1` & `MidPointRequery` & `K=3` compatibility:** `MidPointRequery` consumes spatial `[B, T, Hp, Wp, D]` with no `regs` argument (`models.py:18639`); `K=3` aggregates input/midpoint corrections before the shared trunk (`models.py:18887, 20322`) and expands taps in the decoder (`models.py:10833`), so history storage has `0` `K` multiplier.
- **Optimizer & ZeRO-1 routing:** Verified on live meta builds (`base`, `S8`, `IC2`, `K=3`): tagged root `[18, 2048]` keeps `48/48` MXFP8 (`skipped=0`), `[6]*8` ZeRO-1 (`48,234,496` matrix params/rank), routes into `aux_norms` (`lr=0.0011, wd=0.0`), stays outside ZeRO-1 BF16 matrix all-gather (replicated FP32), and round-trips cleanly with `weights_only=True, strict=True`.
- **Fixed-arity 18-slot `custom_op`:** CPU mock with 18 optional tensor slots, `register_fake`, `register_autograd`, `AutocastCUDA`, and `torch.compile(fullgraph=True, backend="aot_eager")` passed forward + backward (`8.882e-16` accumulation parity).

---

## Part 3 — Review of `docs/b300_power_utilization_profile.md` & `results_vos/profile_b300_power.py`

### 3.1 Lever Dispositions

| Proposed Lever | Gate A Disposition |
|---|---|
| Dynamic `256² B16 → 384² B8 → 512² B4/B8` (+ optional T16 B8) | **Revise, then J&F A/B.** Implement synchronized loader/prefetcher stacking or resize + exact clip/frame/step-prior accounting; guard `K=3 + T=16`. |
| Fixed `mbs=8` from launch | **J&F A/B.** Avoids mid-run buffer transitions; still shifts early NVFP4 eligibility, global batch (`32→64`), update count, and schedule exposure. |
| `PromptPatchEmbed` RGB & prompt `F.linear` rewrite | **Go to production B300 benchmark.** Current layout-aware implementation (`models.py:7753, 7836`) verified to **`8.53e-14`** in FP64 across `K=1/K=3`, NCHW/channels-last, odd sizes, and strict state_dict loading! |
| Hyena Wave-3 spectral cache cap (`320M → 1.2B`) | **Guard & benchmark.** Landed in `#1096`; impacts `512² B12/B16` and `T=16 B8` (`+4.64 / +6.19 GiB` 2-H-block + bwd lifetime); zero delta at `512² T=8 B8` or `640² B8`. |
| Persistent cache & shape prewarming | **Measure cold/warm.** Per-rank caches already enabled (`train_vos.py:42`); `221.4 s` is an outlier estimate, not a proven recoverable compiler bill. |
| Whole-block CUDA Graph / ZClip / A5-cpp / NCCL tuning | **Hold until replay-safe SR seeds & fixed `no_sync` traces.** Keep existing A5-cpp & split-phase gathers. |

### 3.2 `P0` Findings (4 Verified Blockers / Measurement Invalidations)

1. **`[PWR-P0-1]` Changing `loader.batch_size` mid-run breaks pinned host slots, device staging rings, and sampler offsets.**
   - **Locations:** [data.py:3094, 3538, 3638](file:///home/catid/second/src/second_opt/vos/data.py#L3538), [train_vos.py:8496, 10021](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10021).
   - **Proof:** `AsyncVOSBatchPrefetcher` preallocates pinned host slots & device staging rings for the launch batch size, and `flush_gpu_queue()` drains GPU-ready/H2D work only (not worker-queued host slots). Mutating `loader.batch_size` overflows or mismatches slots across main, `mono_t16_to_t8`, and `real_t16` loaders.
   - **Fix:** Either stack `k = stage_mbs // base_mbs` micro-batches on-GPU from a fixed `base_mbs` loader (`#1098`) OR stop/drain producers, reconcile consumed sampler cursors, rebuild both rings across all participating loaders, and assert `(B, T, H, W, K)` before forward.

2. **`[PWR-P0-2]` `K=3 + T=16` silently drops multi-object supervision AND causes rank-divergent `use_mo_step` across DDP ranks!**
   - **Locations:** [synthetic_t16.py:1275, 2205, 2269](file:///home/catid/second/src/second_opt/vos/synthetic_t16.py#L1275), [train_vos.py:631, 10295](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10295).
   - **Proof:** `SyntheticT16BatchAdapter`, the native temporal-crop branch (`synthetic_t16.py:2269`), and `resize_vos_batch_gpu` (`train_vos.py:631`) construct new `VOSBatch` objects WITHOUT `prompt_masks_k`, `target_masks_k`, or `valid_objects`, causing `train_vos.py:10295` to flip `use_mo_step = False`. Worse: while the `T=8/T=16` draw is lockstep across ranks, the real-vs-synthetic `T=16` draw is **per-rank**—so one rank can run `K=3` (`use_mo_step=True`) while a peer runs `K=1` (`use_mo_step=False`) on the SAME DDP step! Also note `mbs=6` at `512² T=16` fails MXFP8 `% 32 == 0` (`synthetic_t16.py:2205`).
   - **Fix:** Propagate all `K` fields (`prompt_masks_k`, `target_masks_k`, `valid_objects`, `present_masks_k`) through `synthetic_t16.py` & `resize_vos_batch_gpu` (or explicitly reject `multi_obj_k > 1` with `T=16` / `mbs` transitions) and synchronize the real/synthetic T=16 draw across ranks.

3. **`[PWR-P0-3]` Harness (`profile_b300_power.py`) can misreport `"real_data": true` and mismatched batch/shape numerators.**
   - **Locations:** [profile_b300_power.py:1191, 1313, 1356, 1469](file:///home/catid/second/results_vos/profile_b300_power.py#L1313), [data.py:3606](file:///home/catid/second/src/second_opt/vos/data.py#L3606).
   - **Proof:** Worker constructs ONE real loader at top-level `B, T`. A JSON point requesting `"real_data": true` falls back to synthetic tensors if that loader is absent yet logs `"real_data": true`; if present at a different `B/T`, throughput/TF/G divide by requested `B/T` instead of consumed tensor shapes (`B4` labeled `B8` = `2×` bogus `clips/s`). Also probes `set_target_hw` while live `data.py:3606` is `set_target_size`.
   - **Fix:** Build the requested loader per point, reject unavailable sources, call `set_target_size`, and compute `clips/s` & `TF/G` from actual consumed `(batch.frames.shape[0], batch.frames.shape[1])`. *(Explicitly synthetic rows at matching shapes are unaffected.)*

4. **`[PWR-P0-4]` The `"pure NVFP4"` ceiling row (`1,019.5 W`, `1,219 TF/G`) actually ran BF16-autocast `VOSMLP(2048, 5504)`!**
   - **Locations:** [profile_b300_power.py:805-806](file:///home/catid/second/results_vos/profile_b300_power.py#L805-L806), [models.py:7491](file:///home/catid/second/src/second_opt/vos/models.py#L7491), [nvfp4_mlp.py:3178](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L3178).
   - **Proof:** `profile_b300_power.py:805` instantiates a bare `VOSMLP(2048, 5504)` with ordinary `nn.Linear`s (never converted to `FP8Linear`), so `enable_nvfp4_mlp` (`nvfp4_mlp.py:3178`) enables **0** layers and silently benchmarks BF16 autocast at `d_ff=5504` (vs SlimB `d_ff=7680`). *(The full-model sweep separately installs `FP8Linear` wrappers at `L1015`, so full-model NVFP4 rows are unaffected.)*
   - **Fix:** Convert to `FP8Linear` first, use SlimB `d_ff=7680`, assert `enabled_count > 0`, and retain kernel trace proof.

### 3.3 `P1` & `P2` Findings, Exact Math & Methodology Audit

- **`[PWR-P1-1]` Variable-`mbs` accounting & calibration gaps (`train_vos.py:8655, 11449, 2265, 9684, 10547`):**
  - `total_frames_seen` already accumulates `cur_B * cur_T * world`, **but `clips_per_step`, `flops_per_step_per_gpu`, logged `clips/s`, cumulative `clips_seen`, and `total_clips_seen` still use launch constant `args.micro_batch_size`!** `SelfCalibratingStepBudget` keys timing by `(HW, T, sprint)` without `mbs` and uses fixed resolution ratios (`1.16, 1.84`). `--save-fork-frac` triggers on step count and does not save batch policy or consumed loader cursors. **Fix:** accumulate actual `cum_clips_seen` & dynamic `step_flops`, key timing & priors by `(HW, T, mbs, sprint)`, and persist batch policy in fork metadata.
- **`[PWR-P1-2]` `no_sync` harness row fails to isolate DDP AllReduce (`profile_b300_power.py:1367, 1389, 1064`, `train_vos.py:10471`):**
  - `model.no_sync()` wraps ONLY `backward()`, leaving `forward()` outside—violating PyTorch DDP's reducer contract (`torch/nn/parallel/distributed.py:1698`) AND disabling `static_graph` worker-wide! Enclose BOTH `forward()` and `backward()` and hold clipping/reducer state identical.
- **`[PWR-P1-3]` Stage-1 precision flip & ring policy (`nvfp4_mlp.py:3076`, `nvfp4_qkv.py:5851`, `attention_3d.py:7353, 3100`, `train_vos.py:10044`):**
  - `256² mbs=16` (`M=32,768 >= 10,000`) flips Stage 1 into NVFP4 MLP+QKV (while S15 FP8 SDPA stays off at `Lq=2,056/4,616`). Specify & test ring-reset policy on eligible-to-eligible transitions and `B=16` cuDNN plan compile/VRAM at eligible shapes (`512²`).
- **`[PWR-P1-4]` Multi-unit recipe shift under larger/dynamic `mbs` (`train_vos.py:10138`, `ema_clip.py:954`, `okls.py:3808`, `muon.py:4086`):**
  - `distractor_ramp_steps=200` spans `6.4k / 12.8k / 25.6k` clips at `B=4/8/16`; `ema_update_every=4` spans `128 / 256 / 512` clips; OKLS & Muon apply shrinkage proportional to `wd * lr^2 / base_lr` (so bumping `lr` shifts effective shrinkage on top of `wd`). A/B unchanged-LR batch scaling separately from LR/WD retuning.
- **`[PWR-P1-5]` `221.4 s` is an outlier estimate, not a proven recoverable compiler bill (`train_vos.py:2365, 42`):**
  - `jit_tracker` attributes any stall above steady-step threshold (data, scheduling, sync, compile) to JIT; persistent per-rank caches are already enabled (`train_vos.py:42`). Measure cold vs warm end-to-end before crediting `+11.1%` updates / `+76 W`.
- **`[PWR-P1-6]` Exact Hyena Wave-3 cache math (`hyena_nd.py:3933, 4193`) — `4.64–6.19 GiB`, NOT `~1.2 GiB`:**
  - `N = B * 2048 * T`, 4 BF16 spectra per H block = `8,448 * N` bytes; 2 retained H-block caches + 1 active backward spectral set = **`4.641 GiB`** (`512² T=8 B12`) and **`6.188 GiB`** (`512² T=8 B16` or `512² T=16 B8`), while `512² T=8 B8` (`268M <= 320M`) and `640² B8` (outside Wave-3 Nyquist-64) have **zero cap delta**. Also cached BF16 spectra change `dK` rounding (`rel ~ 1.6e-3`, not bit-exact).
- **`[PWR-P1-7]` Power fit & `375–390 cl/s` / `995–1,025 W` projection audit (`b300_power_utilization_profile.md:87, 109, 119, 278`):**
  - Reconstructing the 4-component fit across all 19 printed rows yields **`R² = 0.9234, MAE = 36.54 W`** (vs reported `0.9647 / 25.2 W`, underpredicting `512² B8` by `40.2 W`, with 3/4 coefficients hitting bounds), and `TC` vs `stem/decoder` buckets double-list `8.1 ms` TC convs. Reaching `375–390 cl/s` at `512² B8` requires **`-12.93 to -19.50 ms`** net savings (`183.6 → 164.1–170.7 ms`), whereas B8 trace idle is only `4.8 ms` and Hyena gives `0 ms` at `512² T=8 B8`.
- **`[PWR-P1-8]` `PromptPatchEmbed` CPU verification (`models.py:7753-7861`):**
  - Live layout-aware `rgb_proj` + `prompt_proj` implementation in `models.py` (landed during review) passed CPU FP64 parity vs `Conv2d` across `K=1/K=3`, ID embeddings, NCHW & channels-last, and odd sizes `32×48`/`35×49` to **`8.53e-14`** with exact parameter grad strides and strict state_dict loading. B300 `ms` delta vs `Conv2d` remains to be measured in isolation (`48 MiB` patch pack + `103.08 GFLOP` GEMM).
- **`[PWR-P1-9]` Whole-block CUDA Graph SR-seed trap (`nvfp4_mlp.py:202`):** `_next_sr_seed()` advances a Python `int` and would freeze on CUDA-graph replay; move to a device counter before capture.
- **`[PWR-P2-1 / P2-2]`** `167.4` memsets (`0.786 ms`), `42` copies (`1.661 ms`), `650–866 µs` unpack→ZClip gaps (captured with call stacks off across mixed traces), and Rank-4 NUMA hypothesis (`256² B16` still shows `7.2/7.5 ms` skew) need caller/rank-synchronized attribution before editing A5-cpp/NCCL.

### 3.4 Recommended Rollout Sequence
1. Fix the 3 harness defects (`PWR-P0-3`, `PWR-P0-4`, `PWR-P1-2`) so measurements are airtight.
2. Benchmark fixed `mbs=8` K=1 vs `mbs=4` K=1 end-to-end on `600 s` validation J&F (zero buffer-resize risk, clean data-vs-updates read).
3. Benchmark landed `PromptPatchEmbed` (`rgb_proj` + `prompt_proj`) and Hyena `1.2B` cap (`512² B12/B16`, `T=16 B8`) individually on B300.
4. Land dynamic ProgRes `mbs` (`16→8→4` & `16→8→8`) with exact `clips_seen` + `frames_seen` + `(HW, T, mbs, sprint)` C1/C2/C3 calibration + `K=3/T=16` guard (`PWR-P0-2`), then A/B on validation J&F.
5. Defer whole-block CUDA Graphs and NCCL tuning until replay-safe SR seeds and corrected rank-synchronized traces confirm the remaining critical path.

