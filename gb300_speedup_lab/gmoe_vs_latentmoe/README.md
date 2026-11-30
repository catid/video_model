# gmoe_vs_latentmoe — GMoE (arXiv:2611.36205) vs LatentMoE on Blackwell sm_103 / B300

A standalone package for **Grouped MoE** (GMoE, Meituan LongCat, arXiv:2611.36205) and **LatentMoE** (NVIDIA,
arXiv:2601.18089; the `catid/big_train_test` lineage). Both share one fused, deterministic routed-expert
training engine built for Blackwell (`sm_100`/`sm_103`, tested on GB300). The package also contains the T128
FineWeb-10B experiment comparing a ~128M-active high-sparsity MoE against a Dense-128M model.

## Layout
```
moe_bench/
  kernels/expert_ops.py      moe_sm103::expert_ffn_fwd/bwd custom ops (register_fake, AutocastCUDA, autograd)
  kernels/triton_grouped.py  device tile map; fused gather+fc1+act; grouped rows GEMM; gathered K-grouped wgrad
  kernels/triton_fullf.py    full-F fused fc2-dgrad + act-bwd + SonicMoE dgate (F <= 256)
  kernels/topk_select.py     deterministic Triton top-k selection (replaces torch.topk)
  kernels/reference.py       fp64 loop + dense references
  kernels/torch_baseline.py  torchtitan-style eager/compile baseline (torch._grouped_mm; E < 1024 only)
  layers/routing.py          softmax+bias top-k (flat & per-group), aux loss, loss-free bias update
  layers/moe_layers.py       LatentMoE (FG when latent_dim == d), GroupedMoE (GMoE), SwiGLU/ReLU^2 dense FFN
  model.py data.py train.py  plain GPT decoder, modded-nanogpt .bin loader (numpy-free), DDP trainer
configs/t128_*.json          Dense-128M / FG / LatentMoE-a{2,4} (+aligned) / GMoE-G{2,4} (+noscale)
tests/                       test_cpu.py (CPU), test_gpu_kernels.py (GB300)
bench/                       expert-op bench, per-kernel microbench, train-step profiler, inference latency, analysis
run_pilot.sh                 T128 pilot driver (lrsweep | main | seeds)
```

## Kernel engine
FG, LatentMoE and GMoE all reduce to one flat grouped expert FFN over `E` experts. For GMoE, `E = G*N'`, the
expert inputs are the `[T*G, d/G]` sub-rows, and expert `g*N'+i` only receives rows from group `g`:

* **forward:** stable device sort (no host sync) → fused row-gather + fc1 + SwiGLU/ReLU² (saves `H`) → grouped
  fc2 → deterministic FP32 gate-weighted gather-sum combine (no atomics).
* **backward:** fused gathered fc2-dgrad + activation backward + SonicMoE `dgate = <W2^T dY, A>`, so `O` is never
  stored → K-grouped wgrads with in-kernel row gather (empty experts get exact-zero grads) → grouped fc1-dgrad →
  deterministic gather-sum.
* Custom ops `moe_sm103::expert_ffn_{fwd,bwd}` provide non-aliasing `register_fake`, a public
  `Library(...,"IMPL")` AutocastCUDA impl (FP64 preserved), `torch.compile(fullgraph=True)`, and are CUDA-graph safe.
* Verified: fp64 gradcheck for both activations; fp32 and bf16 parity against the fp64 reference across adversarial
  shapes (empty, skewed, last-only, E=1024 with k=32, zero rows, F>256); bitwise determinism; 0 spills and ≤99 KiB
  SMEM for every autotuned config.

**Why not `torch._grouped_mm`?** It is capped at fewer than 1024 groups, and T128 LatentMoE-α4 and GMoE-G4 both
have E=1024. **Why not `torch._scaled_grouped_mm`?** On sm_103 it fails with a launch failure ("Arch conditional MMA
instruction used without targeting appropriate compute capability"), because it is built for sm_100a only.

## Quick start (single GB300 / B300)
```bash
source /home/catid/video_model/gb300_speedup_lab/infra/env.sh   # or your own venv: torch>=2.15, triton>=3.9
python -m pytest -q tests/test_cpu.py && python -m pytest -q tests/test_gpu_kernels.py
python bench/bench_kernels_micro.py 32768
python -m moe_bench.train --config configs/t128_gmoe_g4.json --steps 6103 --batch 16 --lr <LR> --out /tmp/gmoe
```

## 8x B300 (walnut) — DDP, one arm per node or one arm per GPU
```bash
# one arm on 8 GPUs (global batch = 8 x 16 x 2048 = 262k tokens/step):
torchrun --standalone --nproc_per_node 8 -m moe_bench.train --config configs/t128_gmoe_g4.json \
  --steps 9537 --batch 16 --lr <LR> --out /path/runs/gmoe_g4_8gpu
# or 8 independent single-GPU runs (arms x seeds), one per CUDA_VISIBLE_DEVICES index.
```
DDP notes:
* Loss-free bias balancing all-reduces (SUM) the per-expert loads before `update_bias()`, so every rank applies an
  identical update.
* `broadcast_buffers=False`.
* `--time-budget-s` broadcasts the calibrated step count from rank 0, so no rank exits early.
* Expert weights are single stacked tensors, so DDP never sees unused parameters.
* GMoE group-local EP (EP=G, equal-split `all_to_all_single`) is optional future work. At ≤3B params DDP
  replication is simpler and faster.

## big_train_test hookup (optional, walnut)
`LatentMoE(latent_dim=d/4, num_experts=8, top_k=1, shared_gate=True)` reproduces the shape of the
`big_train_test` layer. The big_train_test version also has capacity dropping, which ours does not; ours is dropless.
To swap GMoE in, see `/dev/shm/moe_2611_36205/SPEC.md` §4 for the hook points: `block.py:315`, `config_hnet.py`,
`mixer_seq.py` aux collection, `hnet.py:_init_weights` (mark `merge`/`router_w` `_no_reinit`), and the trainer
`+= moe_aux` plus the `update_bias()` call after `optimizer.step()`.
