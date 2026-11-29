# Environment Audit & 8-GPU Benchmark Proposal

**Host:** `walnut` (Ubuntu 26.04.1 LTS, Linux `7.0.0-38-generic`)
**Workspace:** `/home/catid/second`
**Date:** 2026-11-24

---

## 1. Workspace & Storage State

| Item | Finding |
|---|---|
| Directory `/home/catid/second` | Exists, **completely empty**, permissions `drwxrwxr-x` (`catid:catid`) |
| Git status | **Not** a git repository (`git 2.53.0` is available if we initialize one) |
| `/home` filesystem (`/dev/md0p1`) | `ext4` on **8× 7 TB Samsung `MZTL67T6HB` NVMe RAID6** — **42 TiB total, 31 TiB free** (25% used) |
| `/tmp` (`tmpfs`) | **1006 GiB total, 974 GiB free** |
| `/dev/shm` (`tmpfs`) | **1006 GiB total, 1006 GiB free** (ample shared memory for DDP / DataLoader) |
| OS Resource Limits | `ulimit -n = 1024` (open file descriptors — keep shard count per rank modest); `ulimit -l = 8192 KB`; `ulimit -u = 8,237,107` |

---

## 2. Compute Hardware & Topology

### 2.1 GPUs & Interconnect
- **GPUs:** **8× NVIDIA B300 SXM6 AC** (Blackwell Ultra, compute capability **`sm_103` / `10.3`**), all 8 idle (`0 MiB` used, `0` running processes, Persistence Mode ON, ECC enabled with 0 uncorrected errors).
- **Memory:** **275,040 MiB (~268.6 GiB / ~288 GB) HBM3e per GPU** (**2.15 TiB aggregate GPU memory** across 8 GPUs).
- **Clocks & Power:** Max SM clock `2032 MHz`, max memory clock `3996 MHz`, `1100 W` TDP per GPU, PCIe Gen6 x16 host interface.
- **GPU-to-GPU Topology (`nvidia-smi topo -m` & `nvlink -s`):** Full all-to-all **NV18** NVLink/NVSwitch mesh. Each GPU has **18 NVLink links × 53.125 GB/s unidirectional = 956.25 GB/s unidirectional (~1.91 TB/s bidirectional)**.
- **Driver & System CUDA:** NVIDIA Driver/KMD **615.71.10**, CUDA UMD **13.4**, `nvcc 13.4.92` (`/usr/local/cuda/bin/nvcc`), system `libnccl.so.2.32.3`, `nvidia-fabricmanager` active.
- **Network Interfaces:** Ethernet `bond-data` UP; InfiniBand ports (`ibp*`, `ibs*`) DOWN (single-node 8-GPU workstation; all DDP collectives stay intra-node on NVLink NV18).

### 2.2 CPU & Host Memory
- **CPUs:** 2× **Intel Xeon 6767P** — **128 physical cores / 256 hardware threads** (64 cores/socket, max 3.9 GHz, AVX-512 + AMX BF16/INT8, 672 MiB L3 cache).
- **NUMA Layout:** 4 NUMA nodes, cleanly paired **2 GPUs per NUMA node**:
  - NUMA 0 (CPUs `0-31,128-159`): GPU 0, GPU 1
  - NUMA 1 (CPUs `32-63,160-191`): GPU 2, GPU 3
  - NUMA 2 (CPUs `64-95,192-223`): GPU 4, GPU 5
  - NUMA 3 (CPUs `96-127,224-255`): GPU 6, GPU 7
- **System RAM:** **2.0 TiB** total (`1.9 TiB` available).
- **Build Toolchain:** `gcc/g++ 15.2.0`, `ninja 1.13.2`, `cmake 4.2.3`, `make 4.4.1`.

---

## 3. Software Stack, Local Caches & Critical Operational Notes

### 3.1 Python & ML Packages
- **System Python:** `/usr/bin/python3` is **Python 3.14.4** with minimal packages (`numpy 2.3.5`, `pytest 9.0.2`, **no PyTorch**, **no conda**).
- **`uv 0.13.5`** (`/home/catid/.local/bin/uv`) is installed with managed CPython **3.12.14** and **3.13.15** already present locally and **30 GiB** of cached wheels in `/home/catid/.cache/uv`.
- **Verified Working B300 (`sm_103`) Stack:** Tested against `/home/catid/nexus_optimizer/.venv` (which installs standard PyPI `torch==2.15.0`):
  - **Python 3.13.15** + **`torch 2.15.0+cu132`** (`cuda=13.2`, `sm=(10, 3)`, `cuDNN 92600`, `NCCL (2, 30, 7)`, `Triton 3.9.0`).
  - **PyTorch native SDPA backends verified on `sm_103`:** `CUDNN_ATTENTION` (**OK**), `FLASH_ATTENTION` (**OK**), `EFFICIENT_ATTENTION` (**OK**). No external `flash-attn` build is required.
- **Locally Cached PyPI Wheels in `~/.cache/uv/wheels-v7/pypi/`:**
  - `torch 2.15.0` (`cp313`), `numpy 2.5.4` (`cp313`), `datasets 5.0.1`, `transformers 5.15.0`, `matplotlib 3.11.2` (`cp313`), `pytest 9.0.2`, `pyarrow 26.0.1` (`cp313`), `einops 0.8.2`, `huggingface-hub`, `scipy`, `tokenizers`, `tiktoken`, `triton`.
- **Recommended Dedicated Project Environment Setup (for implementation phase):**
  ```bash
  cd /home/catid/second
  uv venv --python 3.13 .venv
  uv pip install --python .venv/bin/python \
    torch==2.15.0 numpy scipy huggingface_hub matplotlib pytest einops
  ```
  *(Resolves almost entirely from local `~/.cache/uv` in seconds, isolating `/home/catid/second` cleanly from other workspaces.)*

### 3.2 Critical 8-GPU NCCL Finding (Verified Live)
> **MUST SET `NCCL_NVLS_ENABLE=0` FOR ALL MULTI-GPU RUNS.**

Running `torch.distributed.init_process_group("nccl")` across all 8 B300s with default environment variables fails immediately with:
```
NCCL Last Error: Failed to bind NVLink SHARP (NVLS) Multicast memory of size 2097152 :
CUDA error 401 'the operation cannot be performed in the present state'.
Disable NVLS (NCCL_NVLS_ENABLE=0) if you wish to avoid this error in the future.
```
With **`NCCL_NVLS_ENABLE=0`**, 8-GPU NCCL initializes cleanly and achieves full NVLink 5 performance (measured live across all 8 B300 GPUs):

| Tensor Size (BF16) | 8-GPU `all_reduce` Latency | Algo BW | Bus BW |
|---|---:|---:|---:|
| 124M params (248 MB) | **0.70 ms** | 352.4 GB/s | 616.6 GB/s |
| 360M params (720 MB) | **1.91 ms** | 376.6 GB/s | 659.1 GB/s |
| 760M params (1.52 GB) | **3.95 ms** | 384.8 GB/s | 673.4 GB/s |

Recommended launch prefix for all 8-GPU runs:
```bash
NCCL_NVLS_ENABLE=0 OMP_NUM_THREADS=8 \
  /home/catid/second/.venv/bin/torchrun --standalone --nproc_per_node=8 ...
```

### 3.3 Network & Dataset Caches
- **Network:** Verified HTTPS `200` to `https://huggingface.co` and `https://pypi.org`. Single-stream download speed from HuggingFace verified at **15.8 MB/s** (~126 Mbps) on a 10 MB range request (faster with parallel shard downloads).
- **Local HuggingFace Cache (`~/.cache/huggingface`, 135 GiB):**
  - Complete **GPT-2 fast tokenizer** cached at `~/.cache/huggingface/hub/models--gpt2` (`tokenizer.json`, `vocab.json`, `merges.txt`).
  - Only README/metadata (60–76 KiB) cached for `HuggingFaceFW/fineweb-edu` and `HuggingFaceFW/fineweb` (no full text shards cached locally yet).
- **Recommended Dataset Source (Verified Live on HF):** **`kjj0/finewebedu10B-gpt2`** (MIT-licensed pre-tokenized FineWeb-Edu in GPT-2 BPE format, the exact `modded-nanogpt` / `llm.c` benchmark corpus):
  - `finewebedu_val_000000.bin`: **200.0 MB** (`100,000,000` held-out validation tokens).
  - `finewebedu_train_000001.bin` … `finewebedu_train_000099.bin`: **99 shards × 200.0 MB** (`100,000,000` tokens each = 9.9B total).
  - **Verified binary layout:** 1024-byte little-endian header (`256 × int32`: `magic=20240520`, `version=1`, `ntok=100000000`) immediately followed by `ntok × uint16` token IDs (`vocab_size=50257`, EOT=`50256`).
  - Downloading **1 validation shard + 8 training shards (1.8 GB total = 800M train tokens + 100M val tokens)** takes ~1–2 minutes once, requires **zero** tokenization CPU time, and loads via zero-copy `np.memmap`.
  - *(Alternative raw-text fallback: `karpathy/fineweb-edu-100b-shuffle` — 1000 × ~94 MB parquet shards + locally cached `gpt2` tokenizer.)*

---

## 4. Empirical B300 Microbenchmarks: Why Matrix Decomposition Overhead Is Extreme Here

We measured single-B300 (`torch 2.15.0+cu132`, TF32 enabled) latencies for square `N × N` matrix multiplications vs. cuSOLVER decompositions (`eigh`, `svd`, `qr`, `cholesky`):

| Matrix Size `N` | BF16 GEMM | FP32/TF32 GEMM | Pure FP32 GEMM | `eigh` (FP32) | `svd` (FP32) | `qr` (FP32) | `cholesky` (FP32) | **`eigh / BF16`** | **`eigh / TF32`** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.011 ms | 0.012 ms | 0.012 ms | 5.17 ms | 19.68 ms | 1.70 ms | 0.19 ms | **467×** | 430× |
| 1024 | 0.010 ms | 0.012 ms | 0.043 ms | 10.74 ms | 58.64 ms | 3.75 ms | 0.34 ms | **1,067×** | 895× |
| **1536** | **0.010 ms** | **0.013 ms** | **0.117 ms** | **17.15 ms** | **114.38 ms** | **6.13 ms** | **0.49 ms** | **1,659×** | **1,319×** |
| **2048** | **0.013 ms** | **0.026 ms** | **0.298 ms** | **24.16 ms** | **193.35 ms** | **8.55 ms** | **0.64 ms** | **1,927×** | **929×** |
| 3072 | 0.032 ms | 0.069 ms | 0.901 ms | 43.48 ms | 542.43 ms | 15.28 ms | 0.96 ms | **1,353×** | 630× |
| 4096 | 0.082 ms | 0.166 ms | 2.093 ms | 67.58 ms | 1009.76 ms | 22.75 ms | 1.45 ms | **822×** | 407× |

**Key takeaway:** On Blackwell Ultra B300, Tensor Core GEMM throughput has raced far ahead of sequential cuSOLVER eigendecomposition/SVD. The **`eigh / GEMM` gap peaks at `N = 1536–2048` (`1,659×–1,927×` vs BF16, `929×–1,319×` vs TF32)**. Consequently, any real Transformer whose linear layers operate at `d_model = 1536–2048` and `d_ff = 4096` exposes an unmistakable, production-relevant wall-clock gap between exact `eigh`/`svd` preconditioners and GEMM-based iterative decomposition updates.

---

## 5. Recommended 8-GPU Real Model Training Benchmark

### 5.1 Task & Model Architecture
**Task:** Autoregressive causal language modeling (pretraining from scratch) on **FineWeb-Edu** (`kjj0/finewebedu10B-gpt2`, GPT-2 BPE, `vocab_size = 50,304` padded from `50,257` for Tensor Core alignment, sequence length `T = 1024`).

We benchmarked four modern **Llama-style Transformer** candidates (Pre-RMSNorm, RoPE, causal Flash/cuDNN SDPA, SwiGLU MLP, no linear biases, tied input/output embeddings, BF16 autocast) at global batch size **`524,288` tokens/step** (`micro_batch_size = 64 × seq_len = 1024` per GPU × 8 GPUs, `grad_accum = 1`, no activation checkpointing):

| Candidate | `d_model` | Layers `L` | Heads (`d_head`) | `d_ff` (SwiGLU) | Total Params (Non-Emb) | 2D Matrices (`÷8`) | Measured Fwd+Bwd (eager, 1 GPU) | Est. 8-GPU AllReduce | Est. 8-GPU Throughput | Peak VRAM/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1: 360M | 1024 | 24 | 16 (64) | 2816 | 359.8M (308.3M) | 168 (21/GPU) | 227.1 ms | 1.9 ms | ~2.28M tok/s (~534 TF/GPU) | 105.3 GB |
| C2: 417M | 1536 | 12 | 12 (128) | 4096 | 417.0M (339.8M) | 84 *(not ÷8)* | 202.1 ms | 2.2 ms | ~2.55M tok/s (~661 TF/GPU) | 86.9 GB |
| **C3: 530M (Recommended)** | **1536** | **16** | **12 (128)** | **4096** | **530.3M (453.0M)** | **112 (14/GPU, exact 2L/GPU)** | **257.9 ms** | **2.8 ms** | **~2.00M tok/s (~691 TF/GPU)** | **105.3 GB** |
| C4: 682M | 2048 | 12 | 16 (128) | 5120 | 681.9M (578.9M) | 84 *(not ÷8)* | 296.8 ms | 3.6 ms | ~1.74M tok/s (~767 TF/GPU) | 104.3 GB |

### Why **C3 (`530M Llama-style LM: d_model=1536, L=16, n_heads=12, d_head=128, d_ff=4096`)** Is the Optimal Benchmark
1. **Perfect 8-GPU load balance:** `16 layers ÷ 8 GPUs = 2 full layers (14 matrices) per GPU` with **identical matrix shapes on every rank** (`8 × [1536, 1536]`, `4 × [4096, 1536]`, `2 × [1536, 4096]`). Zero stragglers when sharding preconditioners across all 8 GPUs.
2. **Hits the exact B300 decomposition bottleneck:** All 112 hidden 2D weight matrices (453.0M params = **85.4%** of model weights) have dimensions `1536` and `4096` (or `1536` and `2048` when blocked to `max_precond_dim=2048`).
   - **Exact `eigh` cost per refresh (even WITH optimal 8-GPU optimizer sharding):**
     - Unblocked (`22 × 1536 + 6 × 4096` factors per GPU): **`783 ms`** per refresh (`6,262 ms` if replicated!).
     - Blocked at `2048` (`28 × 1536 + 12 × 2048` factors per GPU): **`770 ms`** per refresh (`6,160 ms` if replicated!).
     - Compared to ~261 ms eager (~185 ms `torch.compile`) forward+backward+allreduce:
       - Exact `eigh` every step (`T=1`, zero staleness): **~4.0× slower** end-to-end than AdamW (`1,044 ms` vs `265 ms`)!
       - Periodic exact `eigh` (`T=5` / `T=10`, stale preconditioners): **~1.30×–1.60× slower** when sharded (or **~3.4×–5.8× slower** if replicated).
       - Exact `svd` (if required by any optimizer): **`8,580 ms`** per refresh even when sharded!
   - **Iterative GEMM-based decomposition update (every step `T=1`, 8-GPU sharded):**
     - ~40 factors × ~5 TF32 GEMMs (`~0.02 ms` each) + elementwise ops + `all_gather` of 530M BF16 updated weights (`~2.5 ms` over NV18) ≈ **`15–30 ms/step` total** — **25×–50× faster** than exact `eigh` per refresh while eliminating preconditioner staleness completely!
3. **Abundant VRAM headroom:** `105.3 GB` activations + weights + `~10–35 GB` optimizer states = `~120–145 GB` out of `268.6 GiB` HBM3e per GPU (no activation checkpointing, single microbatch `bs=64`). If any optimizer holds unusually large FP32 states, `bs=32, grad_accum=2` keeps the exact same `524,288` global batch while cutting activation VRAM in half (`~55 GB`).
4. **High GPU utilization:** ~691 TFLOP/s/GPU eager (and higher with `torch.compile` on Transformer blocks), with DDP all-reduce taking only **~2.8 ms (<1.1% of step time)**.

---

## 6. Distributed Execution & Training Protocol

### 6.1 Distributed Architecture (All 8 GPUs)
- **Model Replication & Gradient Sync:** Standard PyTorch `DDP` (`torchrun --standalone --nproc_per_node=8`, `NCCL_NVLS_ENABLE=0`, `gradient_as_bucket_view=True`, `bucket_cap_mb=64`).
- **Distributed Optimizer State (ZeRO-1 / Distributed-Shampoo style, default ON):**
  - Each rank `r ∈ {0..7}` owns layers `{2r, 2r+1}` (14 hidden 2D matrices).
  - After DDP backward produces identical averaged gradients across all ranks, each rank updates the preconditioners, performs exact or iterative matrix decomposition updates, and steps **only its owned 2D matrices**, followed by `dist.all_gather` / `dist.broadcast` of updated BF16/FP32 parameters over NVLink (`~2.5 ms`).
  - Why this is essential: it genuinely uses **all 8 GPUs** for optimizer compute and prevents straw-manning the standard exact-`eigh` baselines with 8× redundant cuSOLVER work.
  - Provide a `--no-shard-optimizer` flag for an optional 50-step micro-benchmark showing replicated vs. sharded scaling.
- **Auxiliary Parameters (Embeddings & RMSNorm):** Treated identically across all runs using standard **AdamW** (1D RMSNorm weights without weight decay; tied `50304 × 1536` token embedding/LM-head with AdamW). Only the **112 hidden 2D matrices** vary across optimizers.

### 6.2 Training Horizon, Hyperparameters & Wall-Clock Budget
- **Token Budget (Full Benchmark Runs):**
  - **1,200 steps × 524,288 tokens/step = 629.1M tokens** (requires 7 train shards + 1 val shard = 1.6 GB download).
  - *(Alternative crisp option if more sweeps are needed: **1,000 steps = 524.3M tokens**; on FineWeb-Edu, a 530M LM drops from `10.82` init loss to `~2.85–3.05` val loss / PPL `~17–21`, cleanly separating AdamW vs. second-order optimizers by ~0.08–0.20 nats.)*
- **LR Schedule & Regularization:** Linear warmup over 5% of steps (`60` steps), cosine decay to `0.1 × peak_lr`, gradient norm clipping `1.0`, weight decay `0.1` (decoupled), deterministic `seed=42` with initial weights broadcast from rank 0.
- **Fair LR Tuning Protocol:** Before full runs, execute a **250-step LR sweep** (3 log-spaced peak LRs per optimizer, ~1.2 min/run on 8× B300) using the exact same initialization and token stream, selecting the lowest step-250 validation loss for each optimizer family.
- **Exact Validation Protocol:** Evaluate every **100 steps** (plus step 0 and final step) on a **fixed 10,485,760-token held-out slice** (`20` batches × `524,288` tokens from `finewebedu_val_000000.bin`, sharded across 8 GPUs and reduced via `all_reduce`, `~3.0 s` per eval). Validation time is excluded from cumulative training wall-clock time.

### 6.3 Planned Optimizer Matrix & Estimated Wall-Clock Budget (1,200 Steps, 8× B300)

| # | Optimizer Configuration | Decomp Mode | Est. Step Time (eager / compiled) | Est. Full Run (1,200 steps) |
|---|---|---|---:|---:|
| 1 | **AdamW** (baseline) | None (diagonal) | ~265 ms / ~190 ms | ~5.3 min / ~3.8 min |
| 2 | **Shampoo — Standard (Exact)** | Periodic `eigh` (`T=10`, sharded)* | ~350 ms / ~275 ms | ~7.0 min / ~5.5 min |
| 3 | **Shampoo — Fast (Iterative)** | Iterative update (`T=1`, sharded) | ~285 ms / ~210 ms | ~5.7 min / ~4.2 min |
| 4 | **OKLS — Standard (Exact)** | Periodic exact (`T=10`, sharded)* | ~350 ms / ~275 ms | ~7.0 min / ~5.5 min |
| 5 | **OKLS — Fast (Iterative)** | Iterative update (`T=1`, sharded) | ~285 ms / ~210 ms | ~5.7 min / ~4.2 min |
| 6 | **3rd Optimizer — Standard (Exact)** | Periodic exact (`T=10`, sharded)* | ~350 ms / ~275 ms | ~7.0 min / ~5.5 min |
| 7 | **3rd Optimizer — Fast (Iterative)** | Iterative update (`T=1`, sharded) | ~285 ms / ~210 ms | ~5.7 min / ~4.2 min |
| 8 | *(Optional)* **Exact `T=1` Zero-Staleness Check** | Exact `eigh` every step (`T=1`) | ~1,045 ms / ~970 ms | 200-step profile (~3.5 min) or full (~20 min) |
| **Total (7 full runs + 200-step `T=1` profile)** | | | | **~47 min eager / ~36 min compiled** |

*\*Exact update frequency `T` (e.g., `T=1` vs `T=5` vs `T=10`) and preconditioner blocking (unblocked vs `max_precond_dim=2048`) should be finalized once `@researcher` publishes `/home/catid/second/docs/algorithm_spec.md` with the exact NeurIPS 2026 poster 154420 equations and OKLS/3rd-optimizer matrix operations.*

---

## 7. Required Telemetry, Timing Breakdown & Reporting Schema

Every benchmark run must record CUDA-event-synchronized (`torch.cuda.Event(enable_timing=True)`) per-step timings (reporting steady-state mean, p50, p95 after a 10-step warmup) to `results/<run_name>/metrics.jsonl` and `results/<run_name>/summary.json`:

1. **Step Timing Breakdown (ms):**
   - `t_data_ms`: memmap batch slice + pinned H2D transfer
   - `t_fwd_ms`: BF16 forward pass + cross-entropy loss
   - `t_bwd_allreduce_ms`: backward pass + overlapped DDP gradient `all_reduce`
   - `t_allreduce_standalone_ms`: measured on periodic profiling steps (e.g., steps 20, 120, 220 via `model.no_sync()` + explicitly timed `all_reduce`) to isolate pure communication time
   - `t_opt_total_ms`: end-to-end `optimizer.step()`, broken down into:
     - `t_opt_stats_ms` (curvature/second-moment factor accumulation)
     - `t_opt_decomp_ms` (exact `eigh`/`svd`/`cholesky` vs. iterative decomposition update)
     - `t_opt_apply_ms` (preconditioner application, momentum, weight decay, weight step)
     - `t_opt_sync_ms` (8-GPU parameter `all_gather`/`broadcast`)
     - `t_opt_aux_ms` (AdamW step on embeddings & RMSNorm)
   - `t_step_total_ms`: total step wall time (excluding eval pauses)
2. **Throughput & Memory:**
   - Global `tokens_per_sec` (`524,288 / t_step_total_s`), per-GPU `tokens_per_sec_per_gpu`, achieved `TFLOP/s/GPU`.
   - `peak_vram_allocated_gb` and `peak_vram_reserved_gb` (max across all 8 ranks).
3. **Convergence Metrics (plotted vs. BOTH optimization steps AND cumulative training wall-clock seconds):**
   - `train_loss`, `grad_norm`, `lr` (every 10 steps).
   - Held-out `val_loss` and `val_ppl = exp(val_loss)` on the fixed 10.49M-token validation slice (every 100 steps).
   - Headline derived metrics in the final comparison table & plots:
     - Final `val_loss` / `val_ppl` at matched token budget
     - **Steps-to-target** and **Wall-clock time-to-target** (time to match AdamW's final validation loss)
     - **Decomposition speedup** (`t_opt_decomp_ms` standard ÷ iterative) and **end-to-end throughput speedup** (`tok/s` iterative ÷ standard)
