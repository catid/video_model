# `walnut_fast_stack_v1` port checklist for `train_vos.py` (G15-A + G17-A Backport Parity)

This is the 18-feature `walnut_fast_stack_v1` (originally locked at `44dd7c5`, updated by **Task G17-A** to backport all 5 Walnut 9-pass audit fixes + `inference_mode` leak hardening into `origin/exp/alf-128m`). Every line reference below points into this repo's read-only `b300_400m_scratch/src/second_opt/vos/train_vos.py`. Evidence is in `walnut_h4k4_runs/g15_fast_stack_lifecycle_stress_gb300_bench.json` (plus G17-A dual-audited 2-node 50-step `ddp_gate` `0/349` param & `0/1075` opt-state parity).

## 1. Files

Copy all of these files, under `gb300_speedup_lab/walnut_h4k4_lab/`.

| File | Role | sha256 |
|---|---|---|
| `g13_walnut_fast_stack_v1.py` | entrypoint (`apply_walnut_fast_stack_v1`) | `fdec1af014127ea8e9d5f16b078be89686fc3c1a1a23cdb3e568dba63d6b3320` |
| `gmoe_bf16_align128_bwd_dw.py` | stack component | `a122f68b57d7ee5e7de4f254559fd614ae7a8d013b9710e58c0f9aff25992544` |
| `g5_elem_memcpy_fusions.py` | stack component | `497c0f559d3fe94cfc8dbc1a9386a0abc6186b149dc5acc0c07e6be0d69cfc6d` |
| `g8_gmoe_gather_opt.py` | stack component | `2e11be98b44bdd4c78cb9a3bda695a3c44a0399780680512271b0b1df5d5bd45` |
| `g8_rmsnorm_sm103.py` | stack component | `5cbb43725beb1df4ad2c7f341d4990589c85e0c2fc74602f8e6f6154caf4da81` |
| `g8_gn_sm103.py` | stack component | `25247123cdb7ffaa0e6f97f498185eec9fd76dade363b74a42b588e7610f5483` |
| `g8_trunk_bw_fusions.py` | stack component | `c48bc4a17c72b69be03aa452acc54d9b66c1b5c6ee5cdeef7d1340390b1a79a8` |
| `g9_fused_rmsnorm_quant_sm103.py` | stack component | `466a176b9965639f0228c67080e1a7dad91986e07d8edb963990e58c166d560f` |
| `g9_vos_aug_motion_exposure_sm103.py` | G9-B #2 data-aug export | `79f51b9e92dd2214d2146ad747bc8b516473a4b29e7743482ff2f8f2cfd2e4bc` |
| `g11_kernel_opt_sm103.py` | stack component | `6f11a3829fd88cd78b35d3788714f8c70ddcc322a1f61421e73a137dd192fa84` |
| `g11_sdpa_bprop_sm103.py` | stack component | `0c467063c09dce9c65f694559099a877c52a81ce0008c56a51cd7d0fb2eda5dc` |
| `g12_kernel_opt_sm103.py` | stack component (G17-A per-module refcount) | `fbd2b4c96f52238340be04c75e18a8915e24517bf6a932fc749ff3e00d85a919` |
| `g12_hyena_prefft_gluon_sm103.py` | stack component | `a1d7f31ed76a554700495e29dcdf1ae8d62c9646e1fb37ae8bfad1f5ba4e53f7` |
| `hyena_a_to_h_and_seam_fusions.py` | stack component (G17-A `inference_mode` guard) | `9e28481e273f1b7ddf1fad72b0f323002a1585ea9cda2bbac87d94cc4056f597` |
| `g13_det_muon_zclip_sm103.py` | stack component (G17-A `reset_step` + CG inval) | `7f1c8047a996766ddca7f754f935ffc0ecf5ee6b4f64f5d124b8a8499a2dd0b3` |
| `g13_kernel_opt_sm103.py` | stack component | `c77bafb58e010bd3e9c62592e321f39c1b2c7719423a175ee7ed3202aab0546b` |
| `g13_gmoe_fc1_gluon_sm103.py` | stack component | `722f6bb56e9dd83d0ca9be30abde13a1c3a8edd31290eea178827ac07ebccb66` |
| `g14_det_ddp_cpp_and_okls_sm103.py` | stack component (G17-A `module_local`/OKLS/`reset_step` + G18-A opt-in `decoupled_buckets`) | `72b3133278660d43eba7faf0755721f2ab653761ed481b9d6a6b49b23567d5e8` |
| `g14_opt_step_sm103.py` | stack component (G17-A halve-first + alias + `is_inference`) | `fdd1c48e35ccd57f82cccb4735a039b6adaee2f7681721b41758a8880ced713a` |
| `g14_gmoe_bwd_sm103.py` | stack component | `da53fa2ed0a7d82f4004f3a85e1b8336099dbc4eb68fc30cbba89c7b40e9816f` |
| `g14_gmoe_wgrad_gather_v2_sm103.py` | stack component (G17-A `cfg_valid` guard) | `7d8ec1e90b9ddbf089ebe571357b23a8f7e6e4a5f112a1560621b9190e61fbb3` |
| `g16_muon_scratch_and_edm2_disk_archive.py` | optional G16-B companion (G17-A `PTR_CACHE_PAIRS` fix) | `a04623ca35a962fbf8f51192501b9547182a4a7206129de92db0d93534b4792f` |
| `stack_435353a_on_h4k4.py` | prerequisite (06c0111 dense-trunk build) | `fd14bd62e5f0f3d4d8ee4eeaa72a68c0e3ab63ab55774c25623b812cf86b56b7` |
| `vos_loss_q4_gen20d.py` | prerequisite (39a1c59 VOSLossQ4Gen20D) | `8e1fc7e01324ce792a6ac5036a76a7aa58f93797f585531a324c64ef36d1672f` |

The G15 evidence harness is not needed for the port: `g15_fast_stack_lifecycle_stress.py` and `test_g15_fast_stack_lifecycle_stress.py`.

## 2. Prerequisites

The stack does not install these. Walnut's build must already contain them.

- **`06c0111` dense-trunk stack.** Apply `apply_walnut_h4k4_dense_trunk_stack` before the stack.
- **`129f9da` G1 ALL.** Apply `patch_walnut_h4k4_g1_fusions(model, enable_a_to_h_defer_out=True, save_qkv_spatial=True, enable_seam2_nvfp4_rht=True)` before the stack.
- **`39a1c59` `VOSLossQ4Gen20D`.** This is the training loss.
- **`fov_norm_rope=True`.** `train_vos` turns this on automatically under ProgRes (L8365). One model then serves 256², 384², 512² and T=16.

## 3. Call order in `train_vos.py`

1. **Build `raw_model` and apply every Stage-0 patch** (§6). Then call `handle = apply_walnut_fast_stack_v1(raw_model, optimizer=None)`. This call must come:
   - **before** `apply_regional_compile` (L8741);
   - **before** `DDP(...)` (L8782);
   - **before** `register_bf16_zclip_comm_hook` (L8795).

   Passing `optimizer=None` is correct here, because `train_vos` builds the optimizer after DDP (L8810).
   - G14-A zero-initializes the OKLS staging buffers when they are allocated, which happens lazily at the first step.
   - G14-B L1's NS CUDA graphs are captured after install.
   - G15 setup B ran in exactly this order and passed: 0 NaN, 0/0 parity, and loss tracked the reference.
2. **Regional compile with `fullgraph=True`** (unchanged).
3. **DDP + `register_bf16_zclip_comm_hook(prefer_cpp=True)`** (unchanged).
   - G13-A/G14-A rebind the trainer's own `from ema_clip import register_bf16_zclip_comm_hook` alias (`trainer_alias_patched=True`). The trainer therefore gets `G14DetBF16ZClipCppHookState` without any edit.
4. **Call `handle.verify_ddp(model)` right after the hook is registered.** It raises if a non-deterministic hook was registered first, or if G14-A is installed without G13-A.
5. **Build the optimizer, `FusedGPUZClip`, `ShardedPowerModelEMA` and `_attach_gmoe_buffer_shadow`** (L8810–8898, unchanged). If an optimizer already exists at step 1, pass it instead of `None`; that is G15 setup A, which also passed.
6. **Training needs no per-step calls.** Keep `handle` alive for the whole run.

## 4. Lifecycle transitions

All of these were verified on live 2-node runs. No stack calls are needed at any of them.

- **ProgRes** (256²/mbs16 → 384²/mbs8 → 512²/mbs8 → Stage-4 T=16 ↔ T=8 interleave).
  - `train_vos`'s handler at L10906–10965 runs unchanged: Q4 cache clear, curvature flush on the T change, amax-ring resets.
  - Each new shape compiles once.
- **FP8/NVFP4 → BF16 cooldown** (L10789–10843: `set_fp8_enabled`, `set_nvfp4_enabled`, `_nvfp4_qkv_active`, FP8 SDPA off, curvature flush).
  - G15 triggered it at progress 0.75 (`rem_steps` 11; the cooldown phase runs 12 steps), not Walnut's p = 0.90. The transition code does not depend on the schedule position.
  - The stack stays installed.
  - The G13-B NVFP4 fc1 lanes stop firing.
  - Every other lane keeps running in BF16.
  - Result: 0 fallbacks, 0 NaN, 0/0 parity.
- **Fork save → fresh build → `--resume-from-fork`** (L10463 / L10570–10620).
  - The stack adds **no `state_dict` keys**, so `load_state_dict(strict=True)` works.
  - In a fresh process, re-apply the stack (§3 step 1) **before** loading.
  - If you tear down mid-process: delete DDP first, then call `handle.uninstall()`. This leaves 0 patch residue, and the mf_bank wrapper is untouched.
  - The save → load round trip is bit-identical (model, every optimizer leaf, zclip, EMA/SWA/GMoE-buffer shadows).
  - Fork layout: `_save_fork_now` writes the model from rank 0 only, plus per-rank optimizer / EMA / zclip shards. On resume every rank's model is therefore re-synced from rank 0, but each rank's optimizer state is not. With the deterministic stack the replicas are bit-identical, so this does not matter.
- **EDM2 tail archive / checkpoint CPU copies** (`_to_cpu_tree`, `_ema_fork_state`). These hold pure tensors only and pass a `torch.load(weights_only=True)` round trip on all 7 dates. They contain no stack state or callables.

## 5. Known behaviours

All of these are upstream and identical with the stack OFF (G15 `stress_prod_control`).

- **Resume is not bit-exact against the uninterrupted run.** The per-step loss differs by ~6e-5 relative, with or without the stack.
  - Cause: the 400M fwd+bwd is not run-to-run bit-deterministic (G14-C replay control: 309/345 grads differ).
  - Cross-rank parity is unaffected, because grads are all-reduced before a deterministic optimizer step.
- **Eager (uncompiled) DDP with `static_graph=True` fails at step 3.** `decoder.iter_corr.{pass1_mask_head,unc_head}` get no gradient. The compiled path is fine. For eager debugging, use `static_graph=False`.
- **Muon NS scratch buffers `A_buf`/`B_buf`** (`muon.py` L2216/L2413, allocated with `torch.empty`) hold uninitialized bytes until the first optimizer step after a (re)build. G15 saw 7 such buffers with NaN after reload. NaN scanners should run after ≥1 step.
- **G14-B L1 keeps small NS problems on Triton by design**: `syrk_fallback` 6 and `poly_fallback` 12 per eager step. The counters stop once NS steps replay from CUDA graphs.
- **Host RAM:** do not hold several full CPU snapshots at once. 7 in-RAM archive dates plus fork copies were ~110 GiB and got the pilot OOM-killed by oomd. Stream archives to disk.

## 6. Stage-0 overlaps: skip or auto-detect

| Already installed by Stage-0? | What the stack does |
|---|---|
| `g8_trunk_bw` (G8-B2), `g4_bwd_dw`, `g5_elem`, `g8_gmoe`, `g12_router_norm`, `g12_padk` (model-scoped) | Auto-detected as `external`. The stack never re-patches or unpatches them. Verified: `g8_trunk_bw` was flagged external, and parity stayed 0/0. |
| `g8_rmsnorm`, `g8_gn` (G8-B1), `g9_rmsnorm_bwd`, `g11_*`, `g12_hyena_prefft`, `g13_*`, `g14_*` (process-scoped) | Refcounted composition. Stage-0's reference and the stack's reference coexist, and the last release restores. Verified: pre-installed G8-B1 was released cleanly. |
| Walnut Gen-23 `mfbank_causal_best` / `mfbank_inward_logit_scale` | Never touched. **Stand-in:** these flags' code is not in this repo, so an instance-level pass-through wrapper with the flags sat on the real `SelfBootstrappedMultiFrameBank`. The stack touched 0 bank keys through install, uninstall and reload, and the wrapper stayed intact. Re-verify once the real Gen-23 diff lands. |
| G1 ALL, dense-trunk stack, `VOSLossQ4Gen20D` | Prerequisites (§2). The stack does not install them, so there is nothing to skip. |
| A deterministic DDP hook registered elsewhere | `handle.verify_ddp` accepts it if it is deterministic and raises otherwise. Register the hook after `apply`. |
