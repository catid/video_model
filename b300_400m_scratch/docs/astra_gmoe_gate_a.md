# Independent Blind Gate-A Design Audit — Gen 12 `GMoE-G4` (`Astra 6.2`, `xhigh`)

- **Auditor:** `astra-bug-hunter` via `codex exec -m gpt-6.2-astra -c model_reasoning_effort="xhigh" --sandbox read-only --ephemeral` (`223,497` tokens; 100% blind — zero `docs/carbon_*` reads; 100% CPU-only `CUDA_VISIBLE_DEVICES=""`; strictly read-only on repo code; race-free immutable `git show bd54035:...` reads).
- **Independent Verification:** Every P0, P1, and P2 finding below was independently verified line-by-line against exact `file:line` in `/home/catid/second` and `bd54035`, plus independent CPU math verification (**0 false positives**).
- **Scope & Caveats:** All checks were read-only and CPU-only. Numerical initialization metrics are explicitly flagged as estimates; B300 latency, peak HBM allocation, kernel spills, and 8-rank distributed parity remain hardware-gate measurements.
- **Target Plan:** [docs/gmoe_b300_integration_plan.md](file:///home/catid/second/docs/gmoe_b300_integration_plan.md) (`Plan`)
- **Upstream Snapshot:** Immutable commit `bd54035` under `gb300_speedup_lab/gmoe_vs_latentmoe/` (shorthand: `bd54035:layers/...`, `bd54035:kernels/...`, `bd54035:configs/...`, `bd54035:WALNUT_TRAINING_GUIDE.md`).

---

## 1. Executive Gate-A Verdict

> **VERDICT: `REVISE DESIGN` (Fix 3 P0 + 10 P1 design defects before writing Gen 12 code)**
> **Counts:** **`3` P0 · `10` P1 · `3` P2 · `0` P3**

### Summary
The core **`G12-A / B / C`** (`G=4, d_g=512, N'∈{128,256}, k'=8, F∈{192,256}`) MoE FFN geometry, full-vocabulary softmax routing math, `int32`/`int64` index headroom up to `E=1024`, empty-expert backward weight gradients, FP8/NVFP4 skip behavior, and `AttnRes` merge compatibility are **sound and viable** for a B300 hardware gate. However, **three P0 architectural gaps block implementing directly from the current spec**:
1. **`[GMOE-P0-1]` Wrong partitioner audited:** `train_vos.py` calls **`partition_vos_model`** (not `partition_generic_model`), which matches only `isinstance(mlp, VOSMLP)` (`w1/w3/w2`) — missing **all four** dense MoE matrices (`proj`, `merge`, `shared.fc1`, `shared.fc2`) — AND sweeps frozen `inner_norm.weight` (`grad=None`) into `aux_no_wd`, permanently disabling `CautiousAdamW._try_fast_flat_step`!
2. **`[GMOE-P0-2]` Expert dim-0 ZeRO-1 does not exist in live `second_opt`:** Live sharding assigns whole 2D `matrix_params` to single ranks, whereas `aux_opt` (`CautiousAdamW`) allocates replicated full-shape FP32 states with no BF16 compute replica / FP32 owner master / dim-0 `all_gather` — and sharding a tensor changes `CautiousAdamW`'s per-parameter alignment normalization unless counts are reduced across ranks.
3. **`[GMOE-P0-3]` Step-0 RMS gate rejects both `G12-A` and `G12-D`:** Exact second-moment math & CPU simulation show `G12-D`'s coherent identity zero-expert branch produces merged routed RMS **`3.68`** vs shared RMS **`0.109`** (**`33.8×` louder than shared**, **`63×` louder than real experts**!), while even `G12-A` lands at **`0.481×`** (below the proposed `[0.6, 1.5]` gate).

In addition, **10 P1s** expose major understatements/incompatibilities in HBM (`47.25–126.0 GiB/rank` live replicated FP32 + 3 EMA + 3 SWA vs `6.19–16.50 GiB` table), `GP4` activation comm (`96.05 MiB/rank` = **`4×`** higher than printed `25.2 MiB`), `GP4 × DP2` reducer/ZClip ownership, `G12-D` `fused_router_sort` sentinel incompatibility & `K_e` bias drift, `packed_counts` double-counting & `train_vos.py:10862` `no_sync()` bug, EMA/SWA/soup buffer semantics, 8-token clip prefix (`4` anchors + `4` registers, not `4`), `fused_gmoe_fs_route`'s output-only `active_experts` API + full-bank FP32→BF16 cast, and `A1_fg`'s `spatial_p95` returning `0` on `0.5%` FG patches + `c_fg` bias windup.

**Recommendation:** Keep **`G12-A`** as the #1 hardware-gate candidate after fixing the optimizer partitioner, expert ZeRO-1/sharding contract, HBM/comm budgets, and step-0 gate; defer **`G12-D`** (needs explicit identity bypass gain + sentinel-safe metadata + bounded real-share controller) and **`G12-E`** (needs supplied-subset router op, top-tail FG stat, eligible-only `c_fg` balancing, and clip-prefix/causality contract) until their revised contracts are signed off.

---

## 2. Verified Findings (Ordered P0 → P2)

### P0

#### `[GMOE-P0-1]` Production `partition_vos_model` Misses All Four Dense MoE Matrices and Breaks Flat `CautiousAdamW` via Frozen `inner_norm`
- **Locations:**
  - [gmoe_b300_integration_plan.md:65-81](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L65-L81)
  - [train_vos.py:8372](file:///home/catid/second/src/second_opt/vos/train_vos.py#L8372) (`partition = partition_vos_model(raw_model)`)
  - [models.py:23992-24075](file:///home/catid/second/src/second_opt/vos/models.py#L23992-L24075) (`VOSMLP` allowlist & residual sweep)
  - [common.py:807, 1071-1132, 2000-2002, 3062](file:///home/catid/second/src/second_opt/optimizers/common.py#L2000-L2002)
  - `bd54035:layers/moe_layers.py:34, 54, 209, 221, 225, 229`
- **Root Cause & Proof:**
  - `Plan §2.1` audited `partition_generic_model` (`common.py:807`), but `train_vos.py:8372` calls **`partition_vos_model(raw_model)`** (`models.py:23992`), which inspects ONLY `if isinstance(mlp, VOSMLP): for role in ("w1", "w3", "w2")`.
  - Running the live VOS partitioner vs generic partitioner on `GroupedMoE` under `blocks.0.mlp`:

| Parameter under `blocks.i.mlp` | Generic Partitioner | Live `partition_vos_model` + `hyb_norokls_normuon_v3` (Before Changes) |
|---|---|---|
| `proj.weight`, `merge.weight` `[2048, 2048]` | `matrix_params` → MLP NorMuon | `aux_decay` → `embedding_params` → auxiliary NorMuon (replicated pre-trunk if v3 promotion enabled; aux AdamW if disabled!) |
| `shared.fc1.weight`, `shared.fc2.weight` | `matrix_params` → MLP NorMuon | Same misrouting into `aux_decay` (never `matrix_params`!) |
| `router_w` `[4, N_slots, 512]` | `embedding_params` | Untagged → `aux_decay`; proposed `_lr_scale` sends it to `aux_siren_pos` & forces `_no_weight_decay=True` (`models.py:24050`) |
| `experts.{w1, w2}` `[E, 2F, 512]`, `[E, 512, F]` | `embedding_params` | `aux_decay` → replicated auxiliary `CautiousAdamW` (3D fails aux NorMuon eligibility) |
| `inner_norm.weight` `[2048]` (`requires_grad=False`) | Excluded | **Swept into `aux_no_wd` (`models.py:24042-24057`)** with permanent `grad=None` → permanently fails `all(p.grad is not None ...)` at [common.py:2001](file:///home/catid/second/src/second_opt/optimizers/common.py#L2001), **disabling the 1-CUDAGraph unified flat `CautiousAdamW` plan!** |

  - Note: Once emitted as `MatrixParamSpec`s under `.mlp.`, all four 2D dense matrices pass the existing `.mlp.` check and land in MLP NorMuon (no `0.030` OKLS misroute). Editing `_is_normuon_matrix_spec` alone fixes none of these failures.
- **Concrete Design Fix:** Update `partition_vos_model` to recognize `VideoGroupedMoE` and emit all four 2D dense matrices (`proj`, `merge`, `shared.fc1`, `shared.fc2`) as `MatrixParamSpec`s, explicitly classify `router_w` and `experts.{w1, w2}`, skip `not p.requires_grad` parameters from optimizer groups while keeping full parameter-coverage accounting, and gate implementation on an end-to-end `create_vos_optimizer` membership test.

#### `[GMOE-P0-2]` 8-Way Dim-0 Expert ZeRO-1 Is Unbuilt Infrastructure (and Changes `CautiousAdamW` Mask Semantics)
- **Locations:**
  - [gmoe_b300_integration_plan.md:74-81, 97-104](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L74-L81)
  - [train_vos.py:8375](file:///home/catid/second/src/second_opt/vos/train_vos.py#L8375)
  - [distributed.py:964-1000](file:///home/catid/second/src/second_opt/distributed.py#L964-L1000) (`build_sharding_plan`)
  - [common.py:1451-1516, 1784-1801, 2375-2440, 3074-3098](file:///home/catid/second/src/second_opt/optimizers/common.py#L2375-L2440)
- **Root Cause & Proof:**
  - Live `build_sharding_plan` (`distributed.py:964-999`) shards ONLY `partition.matrix_params` at **whole-parameter** granularity (`owner_of[id(spec.param)] = r`).
  - `CautiousAdamW` (`common.py:2375-2406, 3098`) runs replicated on every rank, allocates full-shape FP32 `exp_avg` & `exp_avg_sq` (`12 B/param`, not `1.5 B/param`), requires FP32 CUDA parameters for its flat fast path, does NOT retain an FP32 master when given BF16 params (fallback copies back in-place after a temporary FP32 cast), and performs NO dim-0 slice `all_gather`. For `G12-C`, one `w1` is `[1024, 512, 512]`, requiring a brand-new `[128, 512, 512]` (`33.55M`-elem) owner slice in master, `m`, and `v`.
  - **Optimizer-equivalence hazard:** `CautiousAdamW` normalizes its mask using the per-parameter aligned fraction `cnt / n` ([common.py:1494-1496, 2436](file:///home/catid/second/src/second_opt/optimizers/common.py#L1494-L1496)). If 4 shards are 100% aligned and 4 are 0% aligned, full-tensor `CautiousAdamW` applies rescale `2.0` on aligned coordinates whereas independent shard updates apply `1.0`!
- **Concrete Design Fix:** Specify a dedicated dim-0 sharded expert optimizer leaf with explicit slice ownership (`e_start:e_end`), BF16 compute replicas, authoritative FP32 owner master + `m`/`v`, global ZClip scale injection, `all_gather` synchronization before next forward, explicit choice between cross-rank aligned-count reduction vs shard-local cautious normalization, and registration with `set_lr_scale`, `ShardedPowerModelEMA`, fork save/restore, and deferred-step draining.

#### `[GMOE-P0-3]` Step-0 RMS Acceptance Gate Rejects Proposed Initialization for Both `G12-A` and `G12-D` (`33.8×` Identity Blowup!)
- **Locations:**
  - [gmoe_b300_integration_plan.md:24-39, 160](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L24-L39)
  - `bd54035:layers/moe_layers.py:34-42, 54-57, 209-227, 240-264`, `bd54035:model.py:155-165`
- **Root Cause & Proof:**
  - Let $a_i = \gamma p_i \mathbf{1}_{i \in S}$, $b = \sum_{\text{zero}} a_i$, and $q = \|z_g\|^2 / 512$ ($\mathbb{E}[q] = G = 4$). Under the stated init (`w_proj, w_merge ~ N(0, D^-1)`, `router_w ~ N(0, 0.02^2)`, `w1 ~ N(0, 0.02^2)`, `w2 / shared.fc2 ~ N(0, 0.005^2)`), real experts have zero-mean independent `w2` so their variances add incoherently, whereas identity zero-experts add **coherently** onto $z_g$ (`RMS = 2.000`):
    $$v = 512 (0.02)^2 q, \quad s_E^2 = F (0.005)^2 v\,\mathbb{E}[\mathrm{SiLU}(U)^2], \quad \mathbb{E}[\mathrm{MS}(y_{\text{real}})\mid z,p] = s_E^2 \sum_{\text{real}} a_i^2, \quad \mathrm{MS}(y_{\text{zero}}) = q b^2.$$
  - **CPU Initialization Estimate (`102,400` Gaussian-router group draws/arm, `seed=42`, actual Top-8 selection, unit-RMS `x`, independently reproduced):**

| Arm | Single Real RMS | Routed Real Sum RMS | Identity Sum RMS | Merged RMS | Shared RMS | **Merged / Shared** | Per-Logit Grad RMS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **G12-A** | `0.03334` | `0.05387` | `0` | `0.05387` | `0.11203` | **`0.481×`** *(fails `[0.6, 1.5]`!)* | `0.00455` |
| **G12-B** | `0.03333` | `0.06820` | `0` | `0.06820` | `0.11203` | `0.609×` | `0.00414` |
| **G12-C** | `0.03850` | `0.07881` | `0` | `0.07881` | `0.09797` | `0.804×` | `0.00479` |
| **G12-D** | `0.03850` | `0.05846` | **`3.6760`** | **`3.6764`** | `0.10869` | **`33.83×`** *(**`63×`** real!)* | **`0.14218`** |

  - Even under an artificial flat-gate approximation, `G12-D` yields identity RMS `0.743` vs real-sum RMS `0.0111` (`67×`). At step 0, `G12-D`'s identity branch injects a massive random-projection residual (`W_merge(y_zero)`) at every layer `0..7` that drowns both real experts and `SharedFFN`.
- **Concrete Design Fix:** Replace the universal `[0.6, 1.5]` step-0 gate with per-arm analytical reference moments + seeded empirical tolerances. For `G12-D`, introduce a scaled identity bypass gain (e.g., initial multiplier `~0.025` to match `SharedFFN` RMS `~0.109` while preserving non-zero differentiable identity gradients) and validate it in a dedicated micro-ablation before entering the quality screen.

---

### P1

#### `[GMOE-P1-1]` `wrap_with_aux_adamw` Overwrites Explicit `cautious` / `cautious_wd` Flags and `_lr_scale` Forces Zero WD in `partition_vos_model`
- **Locations:** [gmoe_b300_integration_plan.md:67-81](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L67-L81) · [common.py:949-1002, 1358-1398, 2007, 3091-3096](file:///home/catid/second/src/second_opt/optimizers/common.py#L3091-L3096) · [models.py:7589, 24050](file:///home/catid/second/src/second_opt/vos/models.py#L24050)
- **Root Cause & Proof:**
  - Good news first: `CautiousAdamW` flat/cautious Triton kernels and CPU fallback DO honor per-group `eps=1e-16` cleanly (CPU check with `g=1e-12, lr=0.003`: step = `-0.0029997` at `eps=1e-16` vs `-3.0e-7` at `eps=1e-8`).
  - **Bug 1:** `common.py:3091-3096` unconditionally overwrites `g["cautious"]` and `g["cautious_wd"]` from `gname in ("aux_norms", "aux_lr_scaled", "aux_siren_pos", "aux_no_wd")`! A new router group name turns `cautious`/`cautious_wd` back ON, and a 3D group with `cautious=False, cautious_wd=True` rejects the unified flat plan even at `wd=0`.
  - **Bug 2:** `models.py:24050` forces `p._no_weight_decay = True` for any parameter carrying `_lr_scale`, which would strip WD from experts if tagged with `_lr_scale`.
  - **Note on sparse WD:** With unconditional AdamW (`lr=1.0e-3..1.2e-3, wd=0.015..0.02`), constant-LR decay horizon is `~41.7k–66.7k` steps; `k'/N' = 1/16..1/32` is a *per-token* rate yielding `1,024–2,048` token assignments/expert/step at `32,768` tokens (not 16- or 32-step idle gaps).
- **Concrete Design Fix:** Build explicit post-partition router (`base_lr=3e-3, eps=1e-16, wd=0, cautious=False, cautious_wd=False`) and expert groups whose explicit flags are preserved (never overwritten by `group_name`), retag inside `_apply()` (or classify after `.to()`), and specify whether expert WD is unconditional or sign-gated.

#### `[GMOE-P1-2]` HBM Table Understates Live Trainer Footprint by `7.6×` (`47.25–126.0 GiB/rank` Live Replicated FP32 + EMA/SWA)
- **Locations:** [gmoe_b300_integration_plan.md:87, 97, 104](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L87-L104) · [train_vos.py:7695, 8154, 8441, 8530](file:///home/catid/second/src/second_opt/vos/train_vos.py#L8441-L8530) · [ema_clip.py:737-809, 1236](file:///home/catid/second/src/second_opt/vos/ema_clip.py#L737-L809) · [ddp_bf16_zclip_hook.cu:229, 273, 292](file:///home/catid/second/src/second_opt/vos/csrc/ddp_bf16_zclip_hook.cu#L229-L292)
- **Root Cause & Proof:**
  - The plan's `6.19 / 12.38 / 16.50 GiB` (DDP) and `2.81 / 5.625 / 7.50 GiB` (GP) figures equal `5.5P` and `2.5P` bytes (`2B w_bf16 + 2B g_bf16 + 12/8 B master/m/v`) — exact for those tensors alone, **but** live `train_vos.py` stores FP32 model weights (`4B`), FP32 grad/DDP bucket (`4B`), cached BF16 ZClip hook scratch (`2B`), full FP32 `m, v` (`8B`), plus `ShardedPowerModelEMA` (`ema_clip.py:737-809`) clones every unowned param on EVERY rank for `3` FP32 EMA sigmas + `3` FP32 SWA slots (`24B`) = **`42 B/param`**!

| Expert-Only Persistent GiB / Rank | G12-A (`1.21B`) | G12-B (`2.42B`) | G12-C/E (`3.22B`) | G12-D (`1.61B`) |
|---|---:|---:|---:|---:|
| Plan DDP subtotal (`5.5 B/p`) | `6.19` | `12.38` | `16.50` | `8.25` |
| Plan GP4/DP2 subtotal (`2.5 B/p`) | `2.81` | `5.63` | `7.50` | `3.75` |
| Plan DDP + owner-sharded 3×EMA + 3×SWA (`+3.0 B/p`) | `9.56` | `19.13` | `25.50` | `12.75` |
| Live replicated FP32 + 3×EMA + 0×SWA (`30 B/p`) | `33.75` | `67.50` | `90.00` | `45.00` |
| **Live replicated FP32 + 3×EMA + 3×SWA (`42 B/p`)** | **`47.25`** | **`94.50`** | **`126.00`** | **`63.00`** |

  - Additionally, autograd saves `[T_tok*G*k, 2F]` BF16 preactivations (`1.54 GiB/layer` at `F=192`, `2.05 GiB/layer` at `F=256` for `T_tok=65,568`), standard grouped routing materializes a `256.1 MiB` `[65568, 4, 256]` FP32 `probs` tensor, FP32 eval backup (`ema_clip.py:1236`) adds `4.5 / 9.0 / 12.0 GiB`, and a single `G12-C` `w1` grad (`1 GiB`) exceeds `bucket_cap_mb=96`.
- **Concrete Design Fix:** Replace the single HBM row with explicit persistent, training-peak, and eval/fork-peak budgets broken down by dtype, ownership, and lifetime (including `EMA`/`SWA` shadows and preactivations).

#### `[GMOE-P1-3]` `GP4` Activation Comm Is Understated by `4×` (`96.05 MiB/rank`, `8.04 ms` Serialized) & Exposed Latency Claims Are Unverified
- **Locations:** [gmoe_b300_integration_plan.md:89, 95-106](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L89-L106) · [train.py:554-582, 880-910](file:///home/catid/second/src/second_opt/train.py#L554-L582) · [train_vos.py:9619-9631, 11098-11130](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9619-L9631) · [ddp_bf16_zclip_hook.cu:292](file:///home/catid/second/src/second_opt/vos/csrc/ddp_bf16_zclip_hook.cu#L292)
- **Root Cause & Proof:**
  - For distinct-origin `[4, T_tok, 512]` BF16 layout, each rank keeps 1 group and sends **3** `[T_tok, 512]` BF16 slices = **`3 × 32,784 × 512 × 2 B = 96.047 MiB/rank`** per `all_to_all` (the spec wrote `3/4 × [32784, 512] = 24.01 MiB`, missing the factor of `4`!). Over `8` layers × `4` exchanges (fwd dispatch/return + bwd adjoints = `32` calls), serialized payload time at `400.8 GB/s` is **`8.04 ms`** (not `2.1 ms`).
  - Live `ddp_bf16_zclip_hook` executes an **`all_reduce`** (not `reduce_scatter`); retaining it + weight `all_gather` moves `3(7/8)W` instead of `2(7/8)W`:

| Ideal Payload Time at `400.8 GB/s` (ms) | G12-A | G12-B | G12-C/E |
|---|---:|---:|---:|
| DDP8 expert RS+AG | `10.55` | `21.10` | `28.13` |
| DDP8 expert **AR+AG** (live hook) | **`15.82`** | **`31.65`** | **`42.19`** |
| GP4/DP2 expert RS+AG | `1.51` | `3.01` | `4.02` |
| GP4/DP2 expert AR+AG | `2.26` | `4.52` | `6.03` |

  - Also note: switching `mbs=4, T=8` → `mbs=2, T=16` preserves spatial tokens (`32,768`), keeping `~1,024` tokens/expert at `N'=256` (contradicting the `<512` trigger at `Plan:106`), and live `overlap_trunk_opt` runs `aux_opt` in the pre-stem phase rather than overlapping arbitrary expert gathers.
- **Concrete Design Fix:** Correct `GP4` activation traffic (`96.05 MiB/rank/call`, `8.04 ms` serialized payload), distinguish AR+AG vs RS+AG, specify exact collective counts & direction conventions, and remove unmeasured exposed latency claims (`3–5`, `12–16`, `2.4–3.1 ms`) until profiled on B300.

#### `[GMOE-P1-4]` `GP4 × DP2` Lacks a Gradient Reduction, Global ZClip Norm, Loss-Scale, & Group-Routing Ownership Contract
- **Locations:** [gmoe_b300_integration_plan.md:95-112](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L95-L112) · [train_vos.py:8440-8468](file:///home/catid/second/src/second_opt/vos/train_vos.py#L8440-L8468) · [ema_clip.py:1674-1682, 1833-1845](file:///home/catid/second/src/second_opt/vos/ema_clip.py#L1674-L1682)
- **Root Cause & Proof:**
  - A single `WORLD` DDP reducer would average local row 0 on `g=0` with local row 0 on `g=1` (completely different experts!). Conversely, reducing ZClip norm over `dp_pg` omits 3/4 of experts, while summing replicated param norms across `gp_pg` quadruple-counts them. The true global squared norm is $\|g_{\text{replicated}}\|^2 + \sum_{g=0}^3 \|g_{\text{owned}, g}\|^2$. Live `ddp_bf16_zclip_hook` maintains a single accumulator checked against a single `expected_trainable_numel`.
- **Concrete Design Fix:** Define explicit `WORLD` reduction for replicated params (`proj`, `merge`, `shared`, mixers), `dp_pg`-only reduction for owned group `g`'s `router_w` + `experts.{w1, w2}` + `[L, 1, N]` bias counts, exact `1/4` origin-sum normalization to match the 8-origin mean, unique-ownership global ZClip norm, and explicit frame-cue / subset ownership for `G12-E` under `GP4 × DP2`.

#### `[GMOE-P1-5]` `G12-D` Has Incompatible Slot vs Compute IDs, `fused_router_sort` Sentinel Rejection, and Unbounded Fixed-`K_e` Bias Drift
- **Locations:** [gmoe_b300_integration_plan.md:33-37, 149-151](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L33-L37) · `bd54035:layers/moe_layers.py:87-99, 221-225, 265` · `bd54035:layers/routing.py:79, 102, 109-115` · `bd54035:kernels/expert_ops.py:263-276, 347-352` · `bd54035:kernels/fused_router_sort.py:597, 778-794`
- **Root Cause & Proof:**
  - Stock `GroupedMoE` allocates `G * N_slots` (`4 * 192 = 768`) real experts instead of `512` (`4 * 128`) and encodes `g * N_slots + i`.
  - `expert_ops.py`'s stable sort accepts sentinel `id == E` (CPU ref verified zero grads for empty experts & all-sentinel inputs, and FP64 gradcheck passed with differentiable identity sum), **but** `fused_router_sort.py:780` asserts `(flat >= 0) & (flat < num_experts)` (CPU ref rejected `id=3, E=3`!), and under CUDA-Graph capture fills invalid `inv` with `R` while `expert_ops` backward indexes `dgate_r[inv]` before masking!
  - In `Plan:33`'s fixed-$K_e$ controller ($\Delta b_{g,i} = 0.01((K_e/k')/N_{\text{real}} - c_{g,i}/(k' T))$), mean real-bias increment per step is $0.01(K_e/k' - r)/128$ (`+1.302e-5/step` if $K_e=16/3$ vs observed real share $r=0.5$), integrating indefinitely whenever realized real-share differs from the fixed set point; upstream `update_lossfree_bias_prop` (`routing.py:113-115`) uses the *observed* count sum (zero-sum update) with no clamp in `wake`.
- **Concrete Design Fix:** Keep `i_slot ∈ [0, 192)` for gates & counts while mapping compute IDs to `g * 128 + i_slot` (real) vs sentinel `512` (zero); use sentinel-aware sort metadata (do not plug `fused_router_sort`'s counting sort directly into `G12-D`); and either use measured $K_e$ for zero-sum balancing within real slots or add a bounded real-share controller with explicit zero-token handling.

#### `[GMOE-P1-6]` `packed_counts` Needs an Exactly-Once Training-Forward Boundary & `train_vos.py`'s `no_sync()` Misses Forward
- **Locations:** [gmoe_b300_integration_plan.md:108-113, 143](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L108-L113) · [train_vos.py:9378, 9409, 10862, 11008-11016](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10862-L11016) · [models.py:7896, 22168, 22260](file:///home/catid/second/src/second_opt/vos/models.py#L22168) · `bd54035:layers/moe_layers.py:80-85, 265-276`, `bd54035:train.py:78-93, 225-238`
- **Root Cause & Proof:**
  - Stock `GroupedMoE` mutates `last_counts` even during eval/no_grad. In `train_vos.py` (which uses `use_reentrant=False` checkpointing, `no_grad` replay, and shadow evals), adding into `packed_counts` inside FFN double-counts checkpoint recomputation, reading `last_counts` after `grad_accum` loses earlier microbatches, and zeroing `packed_counts` does not clear stale `last_counts` if a layer is skipped.
  - **Existing `train_vos.py` bug exposed for `grad_accum > 1`:** `out = model(...)` at [train_vos.py:10862](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10862) executes **outside** `with model.no_sync():` ([train_vos.py:11008-11016](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11008-L11016)), whereas PyTorch DDP prepares reduction in post-forward (`require_backward_grad_sync`) and requires forward inside `no_sync()`!
  - Also note: at `N'=256`, dense counts = `64 KiB` and `bg + fg` frame counts = `+128 KiB` (`192 KiB` total, not `+64 KiB`).
- **Concrete Design Fix:** Collect per-layer counts exactly once at the outer boundary of each original training forward (before backward; explicitly zeroing skipped layers; excluding eval/shadow/recompute), all-reduce once before updating biases post-backward with a fence before next use, and enclose BOTH forward and backward in `model.no_sync()` when `grad_accum > 1`.

#### `[GMOE-P1-7]` EMA / SWA / In-Eval Shadow Soup, Offline `weighted_soup`, & Fork Save/Restore Have Divergent Buffer Semantics
- **Locations:** [gmoe_b300_integration_plan.md:100-112, 143](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L100-L112) · [ema_clip.py:737, 769, 807, 1236-1250](file:///home/catid/second/src/second_opt/vos/ema_clip.py#L1236-L1250) · [model_soup.py:81-96](file:///home/catid/second/src/second_opt/vos/model_soup.py#L81-L96) · [train_vos.py:1457-1495, 1667-1685, 7691-7706, 10091-10221, 11511-11522](file:///home/catid/second/src/second_opt/vos/train_vos.py#L7691-L7706)
- **Root Cause & Proof:**
  - `ShardedPowerModelEMA` (`ema_clip.py:737, 1236-1250`), SWA, and in-eval shadow soup swap `model.parameters()` **only** — evaluating EMA/SWA weights paired with the raw model's **live** `route_bias`/`b_bg`/`c_fg` buffers!
  - Conversely, offline `weighted_soup` (`model_soup.py:88-96`) averages **all floating `state_dict` entries** (including `route_bias`/`b_bg`/`c_fg`!). Live raw bias, zero bias, and averaged bias can select different Top-K experts for the exact same shadow router weights.
  - On `--save-fork-frac` / `--resume-from-fork`, optimizer discovery walks named children/lists (an unregistered expert leaf silently resumes fresh!), and under `GP4 × DP2` a rank-0-only model snapshot would omit the other 3 expert groups.
- **Concrete Design Fix:** Define one consistent controller-buffer policy (e.g., paired EMA/frozen bias snapshot per shadow candidate, or post-hoc bias calibration) applied uniformly across online eval & offline soup; persist all controller buffers + per-rank expert masters/moments/topology/slice ranges in fork checkpoints with strict presence validation on resume.

#### `[GMOE-P1-8]` `SlimB+IC2` Has `8` Clip-Prefix Tokens (`4` Anchors + `4` Registers), Non-Unit Salience, `K=3` Mid-Logits, Bidirectional Hyena, and `T_window=2..W` Streaming
- **Locations:** [gmoe_b300_integration_plan.md:55-56, 89, 127-138](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L127-L138) · [models.py:3703-3719, 9426-9513, 19279-19291, 19898-19931, 20965-20976, 21541-21555, 22224](file:///home/catid/second/src/second_opt/vos/models.py#L21541-L21555) · [hyena_nd.py:11362-11365](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L11362-L11365) · [eval_vos_streaming.py:1074-1079, 1178-1194, 1251-1258](file:///home/catid/second/results_vos/eval_vos_streaming.py#L1074-L1079)
- **Root Cause & Proof:**
  - `SlimB+IC2` sets `num_registers=4` AND `delta_num_anchors=4` (`models.py:3710-3711, 21541-21555`) → **`8` clip-level prefix tokens** (not `4`). H blocks bypass the prefix (`32,768` tokens at `mbs=4`), while G/A blocks prepend all `8` (`32,800` tokens, not `32,784`; `65,600` at `mbs=8`; `1,032` / `1,608` at synthetic single-frame `512²` / `640²`).
  - `MFBank` mid-logits have shape `[B*K, T, 1, Hp, Wp]` (`[12, 8, 1, 32, 32]` at `K=3, B=4`) before valid-object reduction; detached `mid_salience_map` (`[B, T, Hp, Wp]`) adds `0.5 * sigmoid(margin)` and **can exceed `1.0`**!
  - `corr_bidir_adj=False` in `SlimB+IC2`, **but** early `H` blocks use `spatial_temporal_mode="2d_plus_1d_bidir"` (bidirectional temporal filtering during training), and strict streaming evaluates a sliding window `[prompt, past frames, current]` of length `T_window = 2..W` (not `B=T=1`). Routing clip-prefix tokens via a whole-clip subset union could expand up to `256` experts and leak future-frame info!
- **Concrete Design Fix:** Pass explicit `(B, T, Hp, Wp, prefix_len)` and per-frame cues to frame-aware FFNs; route clip-prefix tokens via a causal policy (e.g., prompt-frame `t=0` subset); define `P_fg` as a detached, valid-object-masked `max` over `K` mapped strictly into `[0, 1]`; and verify causality + latency on the real `T_window=2..W` streaming adapter.

#### `[GMOE-P1-9]` Line 142 Overstates `fused_gmoe_fs_route`'s API (`active_experts` Is an Output) and the `8×` Streaming Speedup
- **Locations:** [gmoe_b300_integration_plan.md:125, 139-151](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L139-L151) · `bd54035:kernels/fused_router_sort.py:473, 517-548, 1027-1070, 1258-1306` · `bd54035:layers/moe_layers.py:59-66` · `bd54035:bench_infer_parity.py:201-216, 459-477` · [eval_vos_streaming.py:793-796, 1075](file:///home/catid/second/results_vos/eval_vos_streaming.py#L793-L796)
- **Root Cause & Proof:**
  - `_gmoe_fs_route_fwd_op` (`fused_router_sort.py:1027-1060`) computes `active = torch.empty((bf, g, frame_m), ...)` internally from uniform frame-average `pbar` — **`active_experts` is an output, NOT an input**! It cannot accept an externally built `24 BG + 8 FG` list without exposing a supplied-subset entry point.
  - While `32/256` gives an exact **`8×` unique-weight capacity ratio** (`96 MiB/layer` vs `768 MiB/layer` BF16 for a single frame), stock `RoutedExperts.forward` (`moe_layers.py:61-65`) casts **both entire banks (`768 MiB/layer`)** to BF16 under autocast if stored in FP32 — and walnut's streaming evaluator keeps FP32 storage under autocast (`eval_vos_streaming.py:793-796`)! Moreover, compact weight gather supports only `F=1` (`[1, G, M]`), whereas streaming windows run `T_window=2..W`.
- **Concrete Design Fix:** Expose a supplied-subset kernel/op (wrapping `_gmoe_fs_token_kernel` with matching backward & tie-breaking), prepack BF16 inference banks (or gather before casting), and report unique expert bytes, cast traffic, DRAM reads, and `T_window` streaming latency separately rather than claiming `0.55B` latency equivalence a priori.

#### `[GMOE-P1-10]` `spatial_p95` Returns `0.0` for Rare `0.5%` FG Specialists, Mixing Cue Scales & Risking `c_fg` Bias Windup
- **Locations:** [gmoe_b300_integration_plan.md:131-143](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L131-L143) · `bd54035:WALNUT_TRAINING_GUIDE.md:66-68` · `bd54035:layers/routing.py:109-115`
- **Root Cause & Proof:**
  - At `P = 1024`, `k_95 = int(0.05 * 1024) = 51` (51st-largest entry). For a specialist firing strongly on **`5` FG patches (`0.49%` — the exact median VOS FG share cited on `Plan:120`!)** and `0` on the other `1,019` patches, **both `quantile(0.95)` and the `51`st-largest entry equal `0.0`** — directly contradicting `Plan:138`'s claim that `spatial_p95` detects specialists firing on `<= 5%` of patches!
  - On `L0..L3`, `t=0` computes `s_fg = 0.5*fg_avg + 0.5*p95` while `t >= 1` (`P_fg = 0`) computes `s_fg = 0.5*p95` (half scale), both competing against the **same** `c_fg [G, N']` bias.
  - Because `M_fg` masks out `M_bg` (`24` experts), any expert permanently chosen in `M_bg` has `fg_frame_counts == 0`; under a naive `1/256` target, its `c_fg` grows by `+0.01/256` every update and abruptly hijacks `M_fg` the moment it leaves `M_bg`. Upstream `update_lossfree_bias_prop` has no eligibility mask.
- **Concrete Design Fix:** Replace `spatial_p95` with a **top-tail mean** (e.g., mean of top-`K_tail`, `K_tail = 8..16` patches, which fires strongly even on 1–5 FG patches!), renormalize weights when `P_fg == 0` (using `1.0 * top_tail` instead of `0.5 * p95`) or separate cue-present/absent bias scales, and distribute each frame's `c_fg` target mass strictly over the **`232` eligible (`∉ M_bg`)** experts with bounded bias clamps.

---

### P2

| ID | Spec & Code Locations | Root Cause & Verified Proof | Concrete Design Fix |
|---|---|---|---|
| **`[GMOE-P2-1]`** | [Plan:8, 39, 50, 57, 149, 158-160](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L39) · `bd54035:kernels/triton_grouped.py:22, 238, 255-268` · `bd54035:kernels/triton_fullf.py:1-30` · `bd54035:kernels/expert_ops.py:39-43, 240, 255, 415-417` · `bd54035:layers/moe_layers.py:249-256` | (1) `triton_grouped.py:258` gates `FULL_F_DAU` on **`f <= 128`** for SwiGLU (`act=0`; `f <= 256` is ReLU² only!), and `FULL_F_FC1` is disabled — so BOTH `F=192` and `F=256` run the **chunked `BN=64`** `dau` kernel (writing `[R, 3]` / `[R, 4]` FP32 `dgate` partials). (2) `moe_layers.py:255` casts router inputs to FP32 even for FP64 input (CPU finite-diff check gave `0.2682` / `0` vs autograd `0.2492`), making whole-layer FP64 gradcheck invalid. (3) `kernels/reference.py` (imported on CPU) is missing from `Plan:8`'s allowlist, and non-BF16 GPU fallback calls `offs.tolist()`. | Name the actual chunked `BN=64` dispatch for SwiGLU `F=192/256`; run FP64 gradcheck against an all-FP64 fixed-margin oracle and compare production FP32/BF16 to it; add `kernels/reference.py` to the allowlist; separate 1-GPU kernel gates from 8-rank parity gates. |
| **`[GMOE-P2-2]`** | [Plan:16-18, 43-52](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L43-L52) · [models.py:3694-3701](file:///home/catid/second/src/second_opt/vos/models.py#L3694-L3701) · [train_vos.py:8369](file:///home/catid/second/src/second_opt/vos/train_vos.py#L8369) | Exact trainable param counts verify `Ctrl = 398,759,984`, `A = 1,531.22M / 398.76M` (`+0.00%`), `B = 2,741.28M / 400.86M` (`+0.53%`), `C/E = 3,521.42M / 400.86M` (`+0.53%`), and `D (K_e=16/3) = 1,928.63M / 385.13M` (**`-3.42%`**, outside `±1%`, peaking at `418.68M` when all 8 picks are real). Frozen `inner_norm` adds `16,384` to `train_vos.py:8369`'s `sum(p.numel())`. | Distinguish trainable vs stored counts, explicitly classify `G12-D` as a dynamic-compute arm (or resize `I_s` to hit `±1%`), and log realized `K_e` & wall-clock time. |
| **`[GMOE-P2-3]`** | [Plan:29-39, 49, 66-77, 160-166](file:///home/catid/second/docs/gmoe_b300_integration_plan.md#L66-L77) · [train_vos.py:7777-7783](file:///home/catid/second/src/second_opt/vos/train_vos.py#L7777-L7783) · `bd54035:configs/t128_gmoe_g4_wake.json` · `bd54035:model.py:155-181` · `bd54035:WALNUT_TRAINING_GUIDE.md:29-49` | (1) `bd54035` applies `out_std`, `bias_mode`, and `routed_scale` outside `GroupedMoE.__init__` (in `model.py:155-181`), and `wake` uses global `eps=1e-16` / `lr=0.0012` while `0.003` + router-only `eps` is the walnut hybrid adaptation. (2) Live Gen 11 Gate control uses `mlp_wd=0.0321, aux_lr=0.0012, embed_wd=0.018` (`Plan` quotes older 600s values `0.0179 / 0.0011 / 0.026`). (3) Disabling autocast does NOT prevent TF32 on FP32 router matmuls because `train_vos.py:7777-7783` sets `matmul_precision="high"` + TF32 enabled. (4) Initial Gaussian `pmax` is already `0.0580` (`N'=128`) and `0.0356` (`N'=256`), far above `1/N'`, so checking `pmax > 1/N'` passes trivially at step 0! | Pin one exact control manifest (Gate vs Full); explicitly pass `out_std=0.005, routed_scale, bias_mode, bias_clip` in `VideoGroupedMoE`; document TF32 vs strict IEEE FP32 on router logits; measure router wakeup relative to **step-0 measured `pmax`/entropy** rather than `1/N'`. |

---

## 3. Verified & Cleared Design Elements

- **Expert Index Widths & `E=1024` Scale Headroom:** `65,568 × 8 = 524,544` is per-group; flattened operator sees `2,098,176` (`2,099,200` with actual 8-token prefix), and largest per-expert `w1` slice has `262,144` elements — all safely within `expert_ops.py:423-426` `int32` guards, with row & expert-base pointer math widened to `int64` (`triton_grouped.py:66-79, 122-140, 292-300`). Tile-map CUDA path supports `E <= 8,192`, fused router supports `N' <= 2,048`, and standalone top-k supports `N' <= 4,096` (`fused_router_sort.py:48-49, 758-762`; `topk_select.py:20, 47`).
- **Empty Experts & BF16 Operator Backward (DDP Safe):** Weight-gradient kernels launch over every expert, zero-init accumulators, iterate `[offs[e], offs[e+1])`, and store full tiles even for empty intervals (`triton_grouped.py:347-383`, `triton_fullf.py:154-160`). Backward always returns full `[E, ...]` gradient tensors, so an expert receiving `0` local tokens will not cause `DDP(find_unused_parameters=False)` to hang (assuming the layer participates in loss).
- **Dense FP8 / NVFP4 Exclusion & `AttnRes` Compatibility:** `fp8_linear.py:949-970` converts only immediate block children with roles `w1/w3/w2` plus named mixer/bridge projections — it will **not** accidentally wrap `proj`, `merge`, or nested `shared.{fc1, fc2}`. `nvfp4_mlp.py:3191-3235` requires `VOSMLP` / `FP8Linear` operands, cleanly skipping `VideoGroupedMoE`. `_ar_run_mlp_delta` ([models.py:22156-22196](file:///home/catid/second/src/second_opt/vos/models.py#L22156-L22196)) restores batch dim for drop path, splits the actual prefix, and delegates to `forward_mlp_delta_normed` (single drop path, no `ls_mlp`), so `G12-A / B / C` plug into `AttnRes` with **zero changes** to [attnres_triton.py](file:///home/catid/second/src/second_opt/vos/attnres_triton.py).
- **Fused Shared SwiGLU `shared.fc1` Under `NorMuon`:** `shared.fc1` (`[2*I_s, D]`) is transposed by `NorMuon` (`muon.py:1671-1699`) to form the well-defined coupled Gram $G_{\text{gate}}^\top G_{\text{gate}} + G_{\text{up}}^\top G_{\text{up}}$ — no intrinsic distortion requiring a split.
- **Upstream Provenance & Holdbacks:** Pinned `bd54035:WALNUT_TRAINING_GUIDE.md:12-14, 56-89` matches the reported `136/136` CUDA / `36/36` CPU pass counts, `0/0 B` upstream spills, `136.3 → 88.24 ms` T128 compile speedup, cold-router diagnostics, rare-FG statistics, and Wave-2 holdback list.
