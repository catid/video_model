# Iso-Parameter (`608M`) & Iso-Time (`521.8 s`) `d_model = 4096` Architecture & Experimental Design Plan

**Author:** `arch-scout`  
**Workspace:** `/home/catid/second`  
**Target Hardware:** 8× NVIDIA B300 SXM6 AC (`sm_103`, 268.6 GiB HBM3e/GPU, NV18 NVLink, PyTorch 2.15 + CUDA 13.2 + Triton 3.9)  
**Target Benchmark to Beat (Current Leader — `results/full_okls_cans/summary.json`):**
- **Model:** 607.6M untied QK-Norm Llama (`d_model=1536, L=16, H=12 [d_head=128], d_ff=4096` SwiGLU; **`453.0M`** non-emb + **`154.5M`** untied emb)
- **Optimizer & Budget:** `OKLS (CANS, T=1)`, **2,000 steps = `1.049B` tokens** (`524,288 tok/step`) in **`521.8 s`** training wall-clock time (`256.5 ms/step`, `694 TF/GPU` non-emb / `~1,009 true TF/GPU` on AdamW)
- **Scores to Beat:** **EMA `val_loss = 3.0725`** (`raw 3.0730`, PPL `21.60`), WikiText-103 PPL **`34.19`**, LAMBADA **`23.68%`** (PPL `128.71`), HellaSwag Norm **`30.50%`** *(Runner-up: `d=1536` Muon `3.1014` in `462.2 s`; AdamW `3.2500` in `456.3 s`)*

**Hard Experimental Constraints:**
1. **Width:** `d_model = 4096` (full 4096-wide residual stream on every Transformer block).
2. **Iso-Parameter:** Total parameter count locked to **`607.6M ± 2%`** (`595.4M – 619.7M`).
3. **Iso-Time:** Training wall-clock time (excl. validation & downstream evals) locked to **`521.8 s`**, with exact step-count calibration so every optimizer completes 100% of its cosine LR decay (`min_lr_ratio = 0.05`) right at `521.8 s`.

---

## 1. Executive Summary & Core Thesis: Can `d=4096` Beat `d=1536` at Iso-Param (`608M`) & Iso-Time (`521.8 s`)?

**Short answer: Yes — if and only if we neutralize the `d=4096` embedding tax and avoid extreme depth starvation (`L=2`).**

Moving from `d=1536` to `d=4096` under a strict **`607.6M ± 2%`** parameter ceiling exposes three coupled physical effects on 8× B300:

1. **The Embedding Tax & `lm_head` FLOP Bottleneck (Why Naive Untied `d=4096` Fails):**
   - At `vocab_size = 50,304`, a single `50304 × 4096` embedding matrix consumes **`206.05M` params** (`33.9%` of the entire budget).
   - **Untied full-width `4096`** burns **`412.09M` params (`67.8%`)** on embeddings alone, leaving only `197.2M` (`L=2` layers!) for the Transformer trunk and wasting **`50.1%` of total FLOPs** in `lm_head` (`1.236 GFLOP/tok`). It is structurally non-competitive.
   - **Tied full-width `4096`** (`206.05M` emb) rescues `~401M` trunk params (`L=4` full-width or `L=8` bottleneck-attention), but still pays `1.236 GFLOP/tok` (`~33%` of total FLOPs) in `lm_head` and suffers step-0 tied self-echo.
   - **Factorized embeddings (`d_emb = 1536`)** — `tok_emb(50304, 1536)` + `emb_proj(1536→4096)` + `lm_proj(4096→1536)` + `lm_head(1536→50304)` — matches the `d=1536` leader's exact output-head rank (`1536`, zero softmax-bottleneck penalty vs. the leader!), costs **`167.1M` untied** (or **`89.8M` tied with separate zero-init `lm_proj`**, unlocking **`520.2M` trunk params = `+14.8%` MORE non-embedding capacity than the leader!**), and cuts `lm_head` FLOPs by **`2.47×`** (`1.236 → 0.501 GFLOP/tok`)!

2. **The B300 Hardware MFU Tailwind (`+20% to +38%` More Tokens in `521.8 s`!):**
   - On 8× B300, the `d=1536, L=16` leader spends **`~45 ms/step`** in memory-bound per-layer ops (16 layers of RMSNorm, QK-Norm+RoPE, SwiGLU, residual adds) and runs `1536×1536` GEMMs at `~1,400 TF/s`.
   - At `d=4096, L=4..8` with GQA 4:1, layer count drops **2×–4×**, cutting per-layer memory-bound and launch overhead by **`~20–30 ms/step`**, while `4096`-wide GEMMs lift B300 Tensor Core efficiency to **`~1,620 TF/s`**.
   - Result: at the **exact same `608M` total parameter count**, our factorized `d=4096` architectures are projected to run at **`175–221 ms/step`** (at `bs=64`) vs. `226–257 ms/step` for `d=1536`, delivering **`1.24B–1.56B` tokens** (or **`4,000–5,450` optimizer steps** at `bs=32`) inside **`521.8 s`** — **`+15% to +38%` more tokens** than the `d=1536` leader (`1.049B`)!

3. **The Fundamental Depth-vs-Width Trade-off at `608M`:**
   - Full-width `d_attn=4096` + wide MLP fits only **`L=4`** layers (`d/L = 1024`), which maximizes B300 throughput (`1.44B–1.56B` tok) but risks shallow compositional depth on LAMBADA/HellaSwag.
   - **Bottleneck Attention (`d_attn=2048` = `H=16, head_dim=128, n_kv=4`)** preserves the full **`d_model=4096` residual stream** and `4096` factor dimension on every weight matrix while unlocking **`L=8` layers** (exact **1 full layer = 7 matrices per GPU**, `1.00×` zero-imbalance ZeRO-1 sharding!) and Llama-3-like `Attn/MLP ≈ 32%–38% / 62%–68%`.
   - **Data Pre-Flight Alert:** Currently `/home/catid/second/data/finewebedu10B` holds `14` train shards (`1.40B` tokens). Because our fastest `d=4096` runs will see up to **`1.56B` tokens** in `521.8 s`, we must download **4 additional shards** (`train_000015..000018`, total `1.80B` tokens, ~15 s) before Stage 3 to prevent epoch wrap-around!

---

## 2. Finalized `607.6M ± 2%` `d=4096` Candidate Architectures (Exact Specs for `@sys-d4096`)

All five primary contenders (`A–E`) plus the tied-ablation control (`D-tied`) stay strictly inside **`600.3M – 613.0M`** (`607.6M ± 1.2%`), preserve **all 7 standard SwiGLU `nn.Linear` modules (`wq, wk, wv, wo, w1, w3, w2`)** per block for 100% apples-to-apples fairness with the `d=1536` SwiGLU leader, and enable **`qk_norm = True`**.

*(Note on 2-matrix `ReLU²` MLP: Switching SwiGLU `3×d_ff` to `ReLU²` `2×(1.5 d_ff)` saves one MLP matrix per layer, e.g., `d_ff=3584` tied `L=8` at `607M`, but introduces an activation-function confounder vs. the SwiGLU leader and changes `MATRIX_ROLE_ORDER`. We therefore standardize on SwiGLU across all primary presets to cleanly isolate `d=4096` width/depth/embedding geometry, and reserve `ReLU²` as an optional post-campaign ablation.)*

### 2.1 Master Architecture Comparison Table (`vocab = 50,304`, `seq_len = 1024`, `head_dim = 128`, `qk_norm = True`)

| ID | Preset Name (`ModelConfig`) | `d_model` | `L` | `H / H_kv` (`d_attn`) | `d_ff` (SwiGLU) | Emb Strategy (`d_emb`) | Total Params (`Δ vs Leader`) | Trunk (Non-Emb) | Emb (+Proj) | Attn / MLP Share | FLOPs / Tok *(Causal / Full)* | `lm_head` FLOP % | 8-GPU Sharding (`Mat/GPU`, Numel / Cubic Imbal) | Design Hypothesis |
|---|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| **REF** | `530m` *(Leader)* | 1536 | 16 | `12 / 12` (`1536`) | 4096 | Untied (`1536`) | **`607.57M`** (`0.00%`) | `453.04M` | `154.53M` | `33% / 67%` | `3.33G` / `3.48G` | `13.9%` | `14–14` (`1.00× / 1.00×`) | Current leader (`3.0725` EMA in `521.8 s`) |
| *NAIVE* | *(Infeasible baseline)* | 4096 | 2 | `32 / 8` (`4096`) | 4608 | Untied (`4096`) | `609.24M` (`+0.27%`) | **`197.15M`** | **`412.09M`** | `43% / 57%` | `2.47G` / `2.52G` | **`50.1%`** | `1–2` (`1.36× / 1.20×`) | **Cautionary:** 68% params & 50% FLOPs lost to emb |
| **A** | **`d4096_l4_ff4608_gqa`** | 4096 | **4** | `32 / 8` (`4096`) | **4608** | Tied (`None`) | **`600.35M`** (`-1.19%`) | `394.30M` | `206.05M` | `42% / 58%` | `3.70G` / `3.80G` | `33.4%` | `3–4` (`1.06× / 1.03×`) | **Pure Vanilla `d=4096`:** Zero tricks (no bottleneck/factorized emb); full `4096` attn + wide `4608` MLP |
| **B** | **`d4096_l4_ff5632_gqa_f1536`** | 4096 | **4** | `32 / 8` (`4096`) | **5632** | Untied (`1536`, std init) | **`611.75M`** (`+0.69%`) | `444.63M` | `167.12M` | `38% / 62%` | `3.31G` / `3.41G` | `16.3%` | `3–4` (`1.09× / 1.02×`) | **Max-Throughput Wide-MLP:** Fastest tok/s (`~1.5B` tok), widest MLP (`5632` factor crushes CANS!), iso-trunk vs `D` |
| **C** | **`d4096_l6_ff2560_gqa_f1536`** | 4096 | **6** | `32 / 8` (`4096`) | **2560** | Untied (`1536`, std init) | **`607.57M`** (**`0.00%`**) | `440.46M` | `167.12M` | `57% / 43%` | `3.33G` / `3.48G` | `16.2%` | `5–6` (`1.07× / 1.06×`) | **Exact-Match Full-Attn `L=6`:** Bit-identical `607,573,504` params & `3.33G` FLOP/tok to leader; full `4096` attn at `L=6` |
| **D** | **`d4096_l8_ff2816_ba2048_f1536`** *(Front-Runner #1)* | 4096 | **8** | `16 / 4` (`2048`) | **2816** | Untied (`1536`, std init) | **`611.78M`** (`+0.69%`) | `444.67M` | `167.12M` | `38% / 62%` | `3.31G` / `3.41G` | `16.3%` | **`7–7` (`1.00× / 1.00×`)** | **Balanced Depth `L=8` + Exact 1L/GPU:** Iso-param/iso-FLOP vs `B` (`444.7M` trunk, `38%/62%`), 2× deeper (`L=8`) for reasoning! |
| **D-tied** | **`d4096_l8_ff2432_ba2048_tied`** *(Ablation Control)* | 4096 | **8** | `16 / 4` (`2048`) | **2432** | Tied (`None`) | **`612.96M`** (`+0.89%`) | `406.92M` | `206.05M` | `41% / 59%` | `3.78G` / `3.88G` | `32.7%` | **`7–7` (`1.00× / 1.00×`)** | **Clean Emb Ablation vs `D`:** Tests full tied `4096` emb vs factorized untied `1536` emb at identical `L=8, d_attn=2048` |
| **E** | **`d4096_l8_ff3584_ba2048_ft1536`** *(Front-Runner #2 / Dark Horse)* | 4096 | **8** | `16 / 4` (`2048`) | **3584** | **Tied `1536` + sep `lm_proj` (std init)** | **`610.02M`** (`+0.40%`) | **`520.17M`** *(+14.8%!)* | `89.85M` | **`32% / 68%`** | `3.76G` / `3.86G` | **`14.3%`** | **`7–7` (`1.00× / 1.00×`)** | **Max-Trunk Dark Horse:** Separate random `emb_proj`/`lm_proj` breaks self-echo cleanly without zero-init saddle trap; **`+67.1M` MORE trunk params than leader**, exact 1L/GPU! |

*FLOPs/tok formulas: Hidden `2D` matmuls $= 6 N_{\text{mat}}$; Causal SDPA $= 6 L T d_{\text{attn}}$ (Full PaLM convention $= 12 L T d_{\text{attn}}$); LM head + emb projections $= 6 V d$ (non-factorized) or $6(V d_{\text{emb}} + 2 d_{\text{emb}} d)$ (factorized).*

### 2.2 Clean Scientific Pairwise Contrasts Built Into `A–E`
Notice how our six presets form four exact controlled experiments with zero hidden confounders:
1. **`B` vs `D` (Pure Depth-vs-Width at Iso-Trunk & Iso-FLOP):** Both have **identical `167.8M` attn, `276.8M` MLP, `167.1M` emb, `3.31G` FLOP/tok**, differing ONLY in `(L=4, d_attn=4096, d_ff=5632)` vs `(L=8, d_attn=2048, d_ff=2816)`.
2. **`A` vs `B` (Tied `4096` vs Factorized Untied `1536` at `L=4`):** Quantifies exact value of factorized `d_emb=1536` (`+50M` trunk, `2.47×` faster LM head, zero self-echo) on full-width `L=4`.
3. **`D-tied` vs `D` vs `E` (Embedding Strategy Triplet at `L=8, d_attn=2048`):** Cleanly compares Full Tied `4096` (`406.9M` trunk) vs Factorized Untied `1536` (`444.7M` trunk) vs Factorized Tied `1536` + zero-init `lm_proj` (`520.2M` trunk!).
4. **`B` vs `C` (MLP-Heavy `L=4` vs Attention-Heavy `L=6` at Full `d_attn=4096`):** Tests whether preserving full 32-head `4096` attention at `L=6` beats wider SwiGLU at `L=4`.

---

## 3. Architectural Hygiene & Exact Implementation Contract for `@sys-d4096`

### 3.1 `ModelConfig` Fields & Presets (`src/second_opt/model.py`)
Add three backward-compatible optional fields to `ModelConfig` (all defaulting to `None` so 100% of existing tests & presets remain unchanged):
- `n_kv_heads: int | None = None` — defaults to `n_heads` (MHA); validate `n_heads % n_kv_heads == 0`.
- `head_dim: int | None = None` — defaults to `d_model // n_heads`; when set explicitly (e.g. `head_dim=128` with `d_model=4096, n_heads=16`), decouples `d_attn = n_heads * head_dim = 2048` and `kv_dim = n_kv_heads * head_dim = 512` from `d_model`. Validate `head_dim % 2 == 0`.
  - Linear shapes become: `wq: (d_attn, d_model)`, `wk: (kv_dim, d_model)`, `wv: (kv_dim, d_model)`, `wo: (d_model, d_attn)`.
  - Fused Triton Q+K RoPE & QK-Norm+RoPE kernels must accept independent `H_q = n_heads` and `H_kv = n_kv_heads` (grid `(B * T, 2)` or separate Q/K launch; note `is_k == 1` uses `H_kv` stride/mask!). Pass `enable_gqa=(self.n_kv_heads != self.n_heads)` to `F.scaled_dot_product_attention`.
- `d_emb: int | None = None` — defaults to `None` (standard `d_emb = d_model`, no projection layers). When set:
  - `self.tok_emb = nn.Embedding(vocab_size, d_emb)`
  - `self.emb_proj = nn.Linear(d_emb, d_model, bias=False)`
  - `self.lm_proj = nn.Linear(d_model, d_emb, bias=False)` *(always separate from `emb_proj`, even when `tie_embeddings=True`!)*
  - `self.lm_head = nn.Linear(d_emb, vocab_size, bias=False)` (shares `self.tok_emb.weight` iff `tie_embeddings=True`).
  - Forward: `x = self.emb_proj(self.tok_emb(input_ids))` → Transformer blocks → `h = self.norm_f(...)` → `h_emb = self.lm_proj(h)` → `_fused_linear_cross_entropy(h_emb, self.lm_head.weight, targets)`.
  - **Parameter partition (`partition_parameters`):** Register `tok_emb.weight`, `lm_head.weight` (if untied), `emb_proj.weight`, and `lm_proj.weight` in `embedding_params` (stepped by auxiliary AdamW, `weight_decay = embed_weight_decay`). This guarantees 100% parameter coverage while keeping `matrix_params` strictly equal to the `7 * n_layers` Transformer block matrices (`1.00×` 1-layer/GPU sharding for `L=8` and clean K-FAC hook ownership).

### 3.2 Critical Initialization Rules for `d=4096` (Saddle-Point & Logit-Variance Guards!)
1. **Width-Scaled `init_std = 1 / sqrt(4096) = 0.015625` (`1/64`)** on all `d4096_*` presets (vs. `0.02` at `d=1536`, where `1/sqrt(1536) = 0.0255`):
   - Prevents initial pre-activation RMS inflation (`1.00` instead of `1.28`) and cuts untied/tied step-0 logit variance by `1.64×`.
   - Residual output projections (`wo`, `w2`) continue using `resid_std = init_std / sqrt(2 * n_layers)` (`0.00552` at `L=4`, `0.00451` at `L=6`, `0.00391` at `L=8`).
   - Expose `--init-std` CLI flag in `train.py` (default `None` → uses preset's `init_std`).
2. **CRITICAL Initialization Rule (`lm_head_zero_init=False` Default + Explicit-Flag Saddle-Point Guard!):**
   - **Default (`lm_head_zero_init=False` on ALL 6 presets `A–E`):** Empirical finding `#71` on FineWeb-Edu showed `--lm-head-zero-init` can trap AdamW in a `+1.20`-nat unigram saddle point without a dedicated huge `lm_head` LR. Therefore all `d4096_*` presets default to **`lm_head_zero_init=False`**: `tok_emb.weight ~ N(0, 0.02)`, `emb_proj.weight ~ N(0, 1/sqrt(d_emb))` (`0.0255`), `lm_proj.weight ~ N(0, 1/sqrt(d_model))` (`0.015625`), and `lm_head.weight ~ N(0, 0.02)` (when untied). Note that on `E` (tied `d_emb=1536`), having independent random `emb_proj` and `lm_proj` breaks the tied-embedding step-0 self-echo cleanly without zero-init!
   - **Explicit `--lm-head-zero-init` guard (if explicitly requested):** Never zero-initialize *both* `lm_proj` and `lm_head` (their product $W_{\text{lm}} W_{\text{proj}}$ has identically zero first-step gradient!). When `d_emb != None` and `tie_embeddings=False`, zero `lm_head.weight` only; when `d_emb != None` and `tie_embeddings=True`, zero `lm_proj.weight` only (keeping `tok_emb == lm_head ~ N(0, 0.02)`).

### 3.3 Exact Preset Dictionary for `ModelConfig.from_preset()`

```python
"d4096_l4_ff4608_gqa": dict(
    vocab_size=50304, d_model=4096, n_layers=4, n_heads=32, n_kv_heads=8,
    head_dim=128, d_ff=4608, d_emb=None, tie_embeddings=True, qk_norm=True,
    lm_head_zero_init=False, init_std=0.015625, max_seq_len=1024,
),
"d4096_l4_ff5632_gqa_f1536": dict(
    vocab_size=50304, d_model=4096, n_layers=4, n_heads=32, n_kv_heads=8,
    head_dim=128, d_ff=5632, d_emb=1536, tie_embeddings=False, qk_norm=True,
    lm_head_zero_init=False, init_std=0.015625, max_seq_len=1024,
),
"d4096_l6_ff2560_gqa_f1536": dict(
    vocab_size=50304, d_model=4096, n_layers=6, n_heads=32, n_kv_heads=8,
    head_dim=128, d_ff=2560, d_emb=1536, tie_embeddings=False, qk_norm=True,
    lm_head_zero_init=False, init_std=0.015625, max_seq_len=1024,
),
"d4096_l8_ff2816_ba2048_f1536": dict(
    vocab_size=50304, d_model=4096, n_layers=8, n_heads=16, n_kv_heads=4,
    head_dim=128, d_ff=2816, d_emb=1536, tie_embeddings=False, qk_norm=True,
    lm_head_zero_init=False, init_std=0.015625, max_seq_len=1024,
),
"d4096_l8_ff2432_ba2048_tied": dict(
    vocab_size=50304, d_model=4096, n_layers=8, n_heads=16, n_kv_heads=4,
    head_dim=128, d_ff=2432, d_emb=None, tie_embeddings=True, qk_norm=True,
    lm_head_zero_init=False, init_std=0.015625, max_seq_len=1024,
),
"d4096_l8_ff3584_ba2048_ft1536": dict(
    vocab_size=50304, d_model=4096, n_layers=8, n_heads=16, n_kv_heads=4,
    head_dim=128, d_ff=3584, d_emb=1536, tie_embeddings=True, qk_norm=True,
    lm_head_zero_init=False, init_std=0.015625, max_seq_len=1024,
),
```
*(In `train.py`, ensure `--no-qk-norm`, `--tie-embeddings` / `--untie-embeddings`, `--lm-head-zero-init` / `--no-lm-head-zero-init`, `--n-kv-heads`, `--head-dim`, `--d-emb`, `--init-std` only override preset values when explicitly passed!)*

### 3.4 Additional `train.py` & `distributed.py` Requirements for Iso-Time Fairness
- **8-GPU Sharding (`distributed.py`):** Existing `build_sharding_plan()` already uses exact layer-contiguous sharding for `L=8` (`1.00×` imbalance!) and greedy LPT by `m^3 + n^3` for `L=4, 6` (`1.02×–1.06×` cubic imbalance, `1.06×–1.09×` numel imbalance — already near-optimal!). Keep this exact LPT rule and add unit tests verifying `L=4, 6, 8` on `world_size=8`.
- **EMA Warmup & Decays (`train.py`):** At `d=1536`, `ema=0.99` beat `0.995` at every eval (`3.0725` vs `3.0764`), and `(1+t)/(10+t)` lagged for short runs (`< 900` steps). Support `--ema-decays 0.985,0.99,0.995` and fused dual/multi-decay Triton EMA (`< 1.5 ms/step`), with optional shorter warmup `(1+t)/(5+t)` (reaches `0.985` at step `262`, `0.99` at step `396`) so Stage 1 (`~600` steps) and Stage 3 (`~2,200–5,000` steps) both benefit cleanly.
- **Iso-Time Step Calibration (`train.py`):** Keep `--steps` deterministic so cosine decay always finishes at `min_lr_ratio = 0.05` on the final step, and add a lightweight `--calibrate-steps-for-budget <sec>` (or a 20-step timing probe in the runner script) computing $N_{\text{steps}} = \lfloor (521.8 - t_{\text{compile\_init}}) / t_{\text{steady}} \rfloor$.

---

## 4. Exact Per-GPU Matrix Shapes, Factor Buckets & HBM Budget (for `@opt-d4096`)

### 4.1 Exact 8-GPU Sharded Matrix & Factor Buckets (`world_size = 8`)

| Preset | Total 2D Mats | Per-Rank Distribution (Exact `build_sharding_plan` Output) | Unique Factor Dims (`r`) to Tune on B300 |
|---|---:|---|---|
| **REF (`530m`)** | 112 | **All 8 ranks:** `14` mats (`56.62M`): `8×(1536,1536), 4×(4096,1536), 2×(1536,4096)` → **`22×1536 + 6×4096`** | `1536, 4096` |
| **A (`l4_ff4608_gqa`)** | 28 | **Ranks 0–3:** `4` mats (`46.14M`): `2×(1024,4096) + 2×(4608,4096 / 4096,4608)` → **`2×1024 + 4×4096 + 2×4608`**<br>**Ranks 4–7:** `3` mats (`52.43M`): `2×(4096,4096) + 1×(4608,4096 / 4096,4608)` → **`5×4096 + 1×4608`** | `1024, 4096, 4608` |
| **B (`l4_ff5632_gqa_f1536`)** | 28 | **Ranks 0–3:** `3` mats (`50.33M`): `1×(1024,4096) + 2×(5632,4096 / 4096,5632)` → **`1×1024 + 3×4096 + 2×5632`**<br>**Ranks 4–7:** `4` mats (`60.82M`): `1×(1024,4096) + 2×(4096,4096) + 1×(5632,4096 / 4096,5632)` → **`1×1024 + 6×4096 + 1×5632`** | `1024, 4096, 5632` |
| **C (`l6_ff2560_gqa_f1536`)** | 42 | **Ranks 0–1:** `5` mats (`58.72M`) → `1×1024 + 2×2560 + 7×4096`<br>**Ranks 2–3:** `5` mats (`52.43M`) → `2×1024 + 1×2560 + 7×4096`<br>**Ranks 4–5:** `6` mats (`56.62M`) → `2×1024 + 3×2560 + 7×4096`<br>**Ranks 6–7:** `5` mats (`52.43M`) → `1×1024 + 3×2560 + 6×4096` | `1024, 2560, 4096` |
| **D (`l8_ff2816_ba2048_f1536`)** | 56 | **All 8 ranks (Exact 1L/GPU):** `7` mats (`55.57M`): `2×(512,4096), 1×(2048,4096), 1×(4096,2048), 2×(2816,4096), 1×(4096,2816)` → **`2×512 + 2×2048 + 3×2816 + 7×4096`** | `512, 2048, 2816, 4096` |
| **D-tied (`l8_ff2432_ba2048_tied`)** | 56 | **All 8 ranks (Exact 1L/GPU):** `7` mats (`50.86M`) → **`2×512 + 2×2048 + 3×2432 + 7×4096`** | `512, 2048, 2432, 4096` |
| **E (`l8_ff3584_ba2048_ft1536`)** | 56 | **All 8 ranks (Exact 1L/GPU):** `7` mats (`65.01M`): `2×(512,4096), 1×(2048,4096), 1×(4096,2048), 2×(3584,4096), 1×(4096,3584)` → **`2×512 + 2×2048 + 3×3584 + 7×4096`** | `512, 2048, 3584, 4096` |

**Priority tuning targets for `@opt-d4096`:**
- Every single `L=8` candidate (`D`, `D-tied`, `E`) has **`7 × 4096` factors per GPU** (accounting for **`70%–85%` of total decomposition cost**!), alongside `3 × {2432, 2816, 3584}`, `2 × 2048`, and `2 × 512`.
- Candidate `B` additionally exercises **`5632`** factors (`2 × 5632` on ranks 0–3), where cubic `CANS` scales as `(5632/4096)^2.55 ≈ 2.25×` per factor while quadratic `"It Cancels"` scales as `(5632/4096)^1.67 ≈ 1.70×`!
- **Rectangular GQA/BA verification:** Verify CUDA Graph capture & replay and Triton `BLOCK_R`/`TILE_COLS` for tall/wide rectangular matrices `(512, 4096)`, `(1024, 4096)`, `(2048, 4096)`, `(4096, 2048)`, `(2816, 4096)`, `(3584, 4096)`, `(4608, 4096)`, and `(5632, 4096)` across `muon`, `okls_fast`, `okls_cans`, `shampoo_fast`, and `kfac_fast`!

### 4.2 Exact Per-GPU HBM Footprint (Calibrated to `< 0.5 GiB` Against Measured `d=1536` Runs)

Our analytical HBM model accounts for FP32 master weights, FP32 grads (`gradient_as_bucket_view`), `ShardingPlan` `all_gather` buffers, DDP BF16 comm overhead, 2× FP32 EMA shadows, auxiliary AdamW states, `FusedLinearCE` logits, layer activations (calibrated to measured `REF`: predicted `75.0 / 75.3 / 79.6 / 79.9 / 80.3 / 77.5 GiB` vs. measured `75.0 / 75.3 / 79.9 / 80.2 / 80.3 / 78.1 GiB`), and exact per-bucket optimizer state + workspace tensors (`S, P, P_bf16, Q_bf16, CansWorkspace, Aw, M, N_buf, U_buf`):

#### Global Batch `524,288 tok/step` (`micro_bs = 64/GPU × T = 1024`) — Out of `268.6 GiB` B300 HBM3e

| Arch | Activations | `adamw` | `muon` | `shampoo_fast` | `okls_fast (k=4)` | `okls_fast (k=8+ec)` | `okls_fast (k=16+ec)` | `okls_cans` | `kfac_fast` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **REF (`d=1536`)** | 62.0 GiB | 75.0 GiB | 75.3 GiB | 79.6 GiB | 79.9 GiB | 80.1 GiB | 80.1 GiB | 80.3 GiB | 77.5 GiB |
| **A (`l4_ff4608`)** | 30.1 GiB | 43.2 GiB | 43.6 GiB | 46.6 GiB | 46.8 GiB | 47.0 GiB | 47.0 GiB | 47.2 GiB | 45.2 GiB |
| **B (`l4_ff5632_f1536`)** | 33.0 GiB | 46.4 GiB | 46.8 GiB | 50.6 GiB | 50.8 GiB | 51.0 GiB | 51.0 GiB | 51.3 GiB | 48.8 GiB |
| **C (`l6_ff2560_f1536`)** | 38.3 GiB | 51.5 GiB | 51.9 GiB | 55.8 GiB | 56.0 GiB | 56.2 GiB | 56.2 GiB | 56.4 GiB | 53.9 GiB |
| **D (`l8_ff2816_f1536`)** | 41.2 GiB | 54.4 GiB | 54.7 GiB | 58.9 GiB | 59.2 GiB | 59.4 GiB | 59.4 GiB | 59.6 GiB | 56.9 GiB |
| **D-tied (`l8_ff2432`)** | 38.7 GiB | 51.9 GiB | 52.2 GiB | 56.2 GiB | 56.5 GiB | 56.7 GiB | 56.7 GiB | 56.9 GiB | 54.3 GiB |
| **E (`l8_ff3584_ft1536`)** | 43.5 GiB | 56.4 GiB | 56.9 GiB | 61.5 GiB | 61.8 GiB | 62.0 GiB | 62.0 GiB | 62.3 GiB | 59.3 GiB |

#### Global Batch `262,144 tok/step` (`micro_bs = 32/GPU × T = 1024`) — Out of `268.6 GiB` B300 HBM3e

| Arch | Activations | `adamw` | `muon` | `shampoo_fast` | `okls_fast (k=4)` | `okls_fast (k=8+ec)` | `okls_fast (k=16+ec)` | `okls_cans` | `kfac_fast` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A (`l4_ff4608`)** | 15.1 GiB | 28.2 GiB | 28.6 GiB | 31.6 GiB | 31.8 GiB | 31.9 GiB | 31.9 GiB | 32.1 GiB | 30.1 GiB |
| **B (`l4_ff5632_f1536`)** | 16.5 GiB | 29.9 GiB | 30.3 GiB | 34.0 GiB | 34.3 GiB | 34.5 GiB | 34.5 GiB | 34.7 GiB | 32.3 GiB |
| **C (`l6_ff2560_f1536`)** | 19.2 GiB | 32.4 GiB | 32.8 GiB | 36.6 GiB | 36.9 GiB | 37.1 GiB | 37.1 GiB | 37.3 GiB | 34.7 GiB |
| **D (`l8_ff2816_f1536`)** | 20.6 GiB | 33.7 GiB | 34.1 GiB | 38.3 GiB | 38.6 GiB | 38.8 GiB | 38.8 GiB | 39.0 GiB | 36.3 GiB |
| **D-tied (`l8_ff2432`)** | 19.3 GiB | 32.6 GiB | 32.9 GiB | 36.9 GiB | 37.2 GiB | 37.4 GiB | 37.4 GiB | 37.6 GiB | 35.0 GiB |
| **E (`l8_ff3584_ft1536`)** | 21.8 GiB | 34.7 GiB | 35.1 GiB | 39.7 GiB | 40.0 GiB | 40.3 GiB | 40.3 GiB | 40.5 GiB | 37.5 GiB |

**Key Memory Takeaway:** Because `L=4..8` + GQA 4:1 cuts activation memory by **30%–51%** vs. `d=1536, L=16`, **every single `608M d=4096` configuration fits under `62.3 GiB` (`< 24%` of B300 HBM3e)** — leaving `> 200 GiB` of free headroom per GPU! Zero activation checkpointing is needed, `FusedLinearCE` runs in full in-place mode (`6.14 GiB < 8 GiB` threshold at `bs=64`), and upgrading `okls_fast` to `k=16` + `exact_cov_tracking=True` adds **`< 0.3 GiB`**!

---

## 5. Projected Step Times, Decomposition Speedups & Iso-Time (`521.8 s`) Budgets

Using our measured B300 single-factor scaling data (`results/ablation_dim_scaling.json`: at `d=4096, B=8`: `eigh = 571.4 ms`, `CANS = 54.65 ms`, `Muon NS = 13.85 ms`, `K1 amort = 4.42 ms`, `K2 amort = 4.53 ms`), calibrated directly against our measured 8× B300 `d=1536` production runs (`results/comparison_table.md`, where fused Triton + CUDA Graph CANS runs `0.457×` of unfused `ablation_scaling.py` CANS, `eigh` matches `1.017×`, `kfac_fast` matches `1.011×`, and `okls_fast` runs `1.436×` incl. pole materialization):

### 5.1 Projected Optimizer Decomposition Latency per Step (Worst GPU, ms/step)

| Arch | `muon` NS-5 | `okls_fast (k=4)` | `okls_fast (k=8)` | `okls_fast (k=8+ec)` *(stats+decomp)* | `okls_cans (T=1)` | `eigh (T=10)` *(amort)* | `eigh (T=1)` | `kfac_fast (k=4)` | `CANS / okls_fast(k=8)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **REF (`d=1536`)** *(measured)* | `2.15 ms` | `7.19 ms` | `10.86 ms` | `12.78 ms` | `24.15 ms` | `70.3 ms` | `649.9 ms` | `6.06 ms` | `2.22×` |
| **A (`l4_ff4608`)** | `5.68 ms` | `5.39 ms` | `7.86 ms` | `9.51 ms` | `21.35 ms` | `49.3 ms` | `492.6 ms` | `3.89 ms` | **`2.72×`** |
| **B (`l4_ff5632_f1536`)** | `6.07 ms` | `6.49 ms` | `9.42 ms` | `12.00 ms` | `26.38 ms` | `59.4 ms` | `594.3 ms` | `4.62 ms` | **`2.80×`** |
| **C (`l6_ff2560_f1536`)** | `5.03 ms` | `6.60 ms` | `9.79 ms` | `11.98 ms` | `24.63 ms` | `60.0 ms` | `599.7 ms` | `4.91 ms` | **`2.52×`** |
| **D (`l8_ff2816_f1536`)** | `3.15 ms` | `7.13 ms` | `10.62 ms` | `12.72 ms` | `26.23 ms` | `64.4 ms` | `644.3 ms` | `5.34 ms` | **`2.47×`** |
| **D-tied (`l8_ff2432`)** | `2.49 ms` | `6.87 ms` | `10.23 ms` | `12.12 ms` | `25.20 ms` | `62.0 ms` | `619.6 ms` | `5.15 ms` | **`2.46×`** |
| **E (`l8_ff3584_ft1536`)** | `4.86 ms` | `7.83 ms` | `11.60 ms` | `14.14 ms` | `29.34 ms` | `70.9 ms` | `709.4 ms` | `5.80 ms` | **`2.53×`** |

**Critical Insight for `@opt-d4096`:** On our `608M` `d=4096` architectures, upgrading `okls_fast` to **`k=8` + orthogonalized Rademacher + `exact_cov_tracking=True`** still costs only **`~9.5–14.1 ms`** total (`stats+decomp`), staying **`2.1×–2.8×` faster than `okls_cans`** (`21.4–29.3 ms`) and **`~50×–63×` faster than `eigh (T=1)`** (`493–709 ms`)! Closing even half of the `0.092`-nat gap between `okls_fast` and `okls_cans` (while getting **`+7% to +12%` more steps/tokens** than `okls_cans` inside `521.8 s`!) puts upgraded `okls_fast` squarely in contention for #1 overall!

### 5.2 Projected Step Time (`ms`) & Iso-Time (`521.8 s`) Steps / Tokens / Chinchilla $D/N_{\text{trunk}}$

*(Note: Steady-state step counts below subtract `~8 s` for step-1 `torch.compile` warmup so actual `train_wall_clock_s` matches `521.8 s` cleanly; `REF` leader achieved `2,000` steps / `1.049B` tok / `D/N_trunk = 2.31` at `256.5 ms/step`.)*

#### A. Global Batch `524,288 tok/step` (`micro_bs = 64/GPU`, `grad_accum = 1`)

| Arch | Est. `Fwd+Bwd` | `adamw` (`ms` / steps / tok) | `muon` (`ms` / steps / tok) | `okls_fast (k8+ec)` (`ms` / steps / tok) | `okls_cans` (`ms` / steps / tok) | `shampoo_fast` (`ms` / steps / tok) | `kfac_fast` (`ms` / steps / tok) | $D / N_{\text{trunk}}$ (`okls_fast`) |
|---|---:|---|---|---|---|---|---|---:|
| **REF (`d=1536`)** *(actual)* | `218.7 ms` | `226.4 / 2265 / 1.19B` | `229.8 / 2232 / 1.17B` | `~239.4 / 2142 / 1.12B` | **`256.5 / 2000 / 1.05B`** | `234.6 / 2186 / 1.15B` | `253.4 / 2024 / 1.06B` | `2.31×` *(CANS)* |
| **A (`l4_ff4608`)** | `182.9 ms` | `188.4 / 2727 / 1.43B` | `194.2 / 2645 / 1.39B` | `199.8 / 2571 / 1.35B` | `212.0 / 2423 / 1.27B` | `195.9 / 2622 / 1.37B` | `199.9 / 2570 / 1.35B` | **`3.42×`** |
| **B (`l4_ff5632_f1536`)** | `169.2 ms` | `175.1 / 2934 / 1.54B` | `181.3 / 2834 / 1.49B` | `189.3 / 2714 / 1.42B` | `204.5 / 2512 / 1.32B` | `184.4 / 2786 / 1.46B` | `188.2 / 2730 / 1.43B` | **`3.20×`** |
| **C (`l6_ff2560_f1536`)** | `176.6 ms` | `182.4 / 2816 / 1.48B` | `187.6 / 2738 / 1.44B` | `196.4 / 2616 / 1.37B` | `209.9 / 2447 / 1.28B` | `191.6 / 2681 / 1.41B` | `198.2 / 2592 / 1.36B` | **`3.11×`** |
| **D (`l8_ff2816_f1536`)** | `178.1 ms` | `183.9 / 2793 / 1.46B` | `187.2 / 2744 / 1.44B` | `198.7 / 2585 / 1.36B` | `213.0 / 2412 / 1.26B` | `193.6 / 2653 / 1.39B` | `201.4 / 2551 / 1.34B` | **`3.05×`** |
| **D-tied (`l8_ff2432`)** | `195.3 ms` | `200.9 / 2557 / 1.34B` | `203.5 / 2524 / 1.32B` | `214.8 / 2392 / 1.25B` | `228.6 / 2247 / 1.18B` | `210.0 / 2446 / 1.28B` | `217.8 / 2359 / 1.24B` | **`3.08×`** |
| **E (`l8_ff3584_ft1536`)** | `198.5 ms` | `204.9 / 2507 / 1.31B` | `209.9 / 2447 / 1.28B` | `221.4 / 2320 / 1.22B` | `237.5 / 2163 / 1.13B` | `215.7 / 2382 / 1.25B` | `223.3 / 2300 / 1.21B` | **`2.34×`** *(on 520M!)* |

#### B. Global Batch `262,144 tok/step` (`micro_bs = 32/GPU`, `grad_accum = 1`) — Critical-Batch-Size Advantage!

| Arch | Est. `Fwd+Bwd` | `adamw` (`ms` / steps / tok) | `muon` (`ms` / steps / tok) | `okls_fast (k8+ec)` (`ms` / steps / tok) | `okls_cans` (`ms` / steps / tok) | `shampoo_fast` (`ms` / steps / tok) | `kfac_fast` (`ms` / steps / tok) | Step Multiplier vs `bs=64` |
|---|---:|---|---|---|---|---|---|---:|
| **A (`l4_ff4608`)** | `97.1 ms` | `102.5 / 5012 / 1.31B` | `108.3 / 4744 / 1.24B` | `114.0 / 4507 / 1.18B` | `126.2 / 4071 / 1.07B` | `110.0 / 4670 / 1.22B` | `114.1 / 4503 / 1.18B` | `1.68×–1.84×` |
| **B (`l4_ff5632_f1536`)** | `89.8 ms` | `95.7 / 5368 / 1.41B` | `101.9 / 5042 / 1.32B` | `109.9 / 4675 / 1.23B` | `125.1 / 4107 / 1.08B` | `105.0 / 4893 / 1.28B` | `108.8 / 4722 / 1.24B` | `1.63×–1.83×` |
| **C (`l6_ff2560_f1536`)** | `93.9 ms` | `99.7 / 5153 / 1.35B` | `104.9 / 4898 / 1.28B` | `113.7 / 4518 / 1.18B` | `127.1 / 4042 / 1.06B` | `108.9 / 4718 / 1.24B` | `115.4 / 4452 / 1.17B` | `1.65×–1.83×` |
| **D (`l8_ff2816_f1536`)** | `95.0 ms` | `100.8 / 5097 / 1.34B` | `104.1 / 4935 / 1.29B` | `115.6 / 4444 / 1.17B` | `129.9 / 3955 / 1.04B` | `110.5 / 4649 / 1.22B` | `118.3 / 4343 / 1.14B` | `1.64×–1.83×` |
| **D-tied (`l8_ff2432`)** | `104.1 ms` | `109.7 / 4683 / 1.23B` | `112.3 / 4575 / 1.20B` | `123.6 / 4156 / 1.09B` | `137.4 / 3739 / 0.98B` | `118.8 / 4324 / 1.13B` | `126.6 / 4058 / 1.06B` | `1.66×–1.83×` |
| **E (`l8_ff3584_ft1536`)** | `105.6 ms` | `112.0 / 4587 / 1.20B` | `117.0 / 4391 / 1.15B` | `128.5 / 3998 / 1.05B` | `144.6 / 3553 / 0.93B` | `122.8 / 4184 / 1.10B` | `130.4 / 3940 / 1.03B` | `1.64×–1.83×` |

### 5.3 Batch Size Analysis (`262K` vs `524K` vs `1.05M` Tokens/Step)
- **`1.05M tok/step` (`bs=128/GPU`):** **Rule out** for `521.8 s` iso-time training! It cuts optimizer steps in half (`~1,100–1,400` steps), pushing well above the `~250K–450K` critical batch size $B_{\text{crit}}$ of a `608M` model at `~1.3B` tokens and degrading validation loss.
- **`262K` (`bs=32/GPU`) vs `524K` (`bs=64/GPU`):** **High-value empirical trade-off to test directly in Stage 1!**
  - At `bs=32`, each GPU still processes `32,768 tokens/microbatch` (`[32768, 4096] @ [4096, d_ff]`), preserving `> 95%` of B300 GEMM efficiency while giving **`1.64×–1.83×` MORE gradient steps** (`~4,000–5,100` steps vs `~2,400–2,800`!) at only a **`10%–18%` total-token reduction** (due to fixed per-step optimizer latency).
  - Under McCandlish et al.'s critical-batch-size law $D(B) = D_{\min}(1 + B/B_{\text{crit}})$, if $B_{\text{crit}} \approx 300\text{K}$ for `AdamW`/`Muon`/`OKLS` at `1.2B` tokens, halving `B: 524K → 262K` boosts per-token sample efficiency by **`~25%–32%`** — more than offsetting the `10%–14%` throughput cost for `adamw`, `muon`, `shampoo_fast`, and `okls_fast` (whereas `okls_cans`, paying `26–29 ms/step` constant decomp overhead, loses `~18%` tokens at `bs=32` and may still prefer `bs=64`, which we verify directly!).

---

## 6. Rigorous 3-Stage Iso-Time Experimental Protocol (`~115 min` Total on 8× B300)

### Pre-Flight Preparation (`~1 min`)
1. Download 4 extra FineWeb-Edu shards (`train_000015..000018`, bringing training corpus from `1.40B` → **`1.80B` tokens**) so zero `521.8 s` runs wrap epoch 1:
   `python scripts/download_data.py --num-train-shards 18 --workers 8`
2. Verify all unit tests pass after `@sys-d4096` and `@opt-d4096` land their upgrades, and run a 20-step 8-GPU timing calibration per `(arch, batch_size, optimizer)` to determine exact steady `t_step` and `t_compile_init` so every run sets $N_{\text{steps}} = \lfloor (T_{\text{budget}} - t_{\text{compile\_init}}) / t_{\text{step}} \rfloor$ and completes **100% of cosine decay (`min_lr_ratio = 0.05`)** at exact target wall-clock time!

### Stage 1: Fast Architecture, Embedding & Batch-Size Bake-Off (`~21 min`, `120 s` Matched-Wall-Clock Runs)
Every Stage 1 run is calibrated to **`120.0 s`** training wall-clock time (`~130 s` wall incl. startup/eval; `warmup = 5%` of steps, `min_lr_ratio = 0.05`, `--ema-decays 0.985,0.99,0.995`, `seed = 42`, `eval_every = N_steps // 2`).

| Sub-Stage | Runs | Configs Tested | Purpose & Selection Criterion | Est. Time |
|---|---:|---|---|---:|
| **1A. Architecture & Emb Sweep (`bs=64`, `muon`)** | **6** | `A`, `B`, `C`, `D`, `D-tied`, `E` (`muon`, `lr=3.0e-3`, `aux_lr=8e-4`, `wd=0.1`) | Directly rank all 6 `608M` `d=4096` architectures at iso-time (`120 s`); resolves `L=4` vs `L=6` vs `L=8`, full-attn vs `ba2048`, and tied-4096 vs untied-1536 vs tied-1536-zero-`lm_proj` | `13.0 min` |
| **1B. Optimizer-Invariance Check (`bs=64`, `okls_fast`)** | **2** | Top 2 from Stage 1A on upgraded `okls_fast` (`lr=1.5e-2`, `aux_lr=8e-4`) | Confirms architecture ranking holds under second-order curvature preconditioning (not a Muon-only artifact!) | `4.3 min` |
| **1C. Batch-Size Bake-Off (`bs=32` vs `bs=64`)** | **2** | Winner #1 at `bs=32` (`262K`) on `muon` (`lr=2.1e-3`) + upgraded `okls_fast` (`lr=1.05e-2`) | Empirically settles `262K` vs `524K` global batch inside matched wall-clock time (scaling LR by `~1/sqrt(2)` for fair comparison) | `4.3 min` |
| **Stage 1 Total** | **10** | **Selects Top 2 `d=4096` Archs (`Arch #1`, `Arch #2`) + Winning Batch Size (`B*`)** | Rank by lowest `120 s` EMA val loss (tie-break: `L=8` compositional depth & lower `delta_long`) | **`21.6 min`** |

### Stage 2: Disciplined 2-Pass Hyperparameter Tuning on `Arch #1` (`~35 min`, `75 s` Cosine-Decayed Runs)
Before any full `521.8 s` run, tune **all 5 optimizer families** equally on the Stage 1 winner (`Arch #1`, winning batch size `B*`, `75 s` train ≈ `85 s` wall → `~350–750` steps with full cosine decay, `warmup = 5%`, `min_lr_ratio = 0.05`, `--ema-decays 0.985,0.99,0.995`):

#### Stage 2A: 4-Point Log-Spaced Peak-LR Sweep (`20 runs × ~85 s ≈ 28.3 min`)
*(Boundary-Safety Rule: if any family's best LR lands on an endpoint without diverging, automatically run +1 boundary extension step `0.5×` or `1.6×`!)*

| Order | Family | Sweep Optimizer | 4-Point Peak-LR Grid (Width-Adapted for `d=4096`) | Fixed Stage-2A Hparams |
|---:|---|---|---|---|
| **1** | **AdamW** | `adamw` | `{3e-4, 6e-4, 1.0e-3, 1.5e-3}` | `betas=(0.9, 0.95)`, `eps=1e-8`, `wd=0.1`, `embed_wd=0.0` → **sets `aux_lr` for #2–#5** *(also checks `aux_lr=1.0e-3` if `d_emb=1536` and hidden `lr <= 6e-4`!)* |
| **2** | **Muon** | `muon` | `{1.5e-3, 3.0e-3, 5.0e-3, 8.0e-3}` | `momentum=0.95`, `nesterov=True`, `ns_steps=5`, `scale_mode="moonlight"`, `wd=0.1`, `aux_lr=adamw_aux` |
| **3** | **OKLS** | `okls_fast` *(upgraded)* | `{7.5e-3, 1.5e-2, 3.0e-2, 5.0e-2}` | `beta1=0.9684`, `beta2=0.9482`, `eps=1e-9`, `wd=0.0303`, upgraded `q=4`, best `@opt-d4096` sketch (`k=8` + ortho + `exact_cov`), `aux_lr=adamw_aux` |
| **4** | **Shampoo** | `shampoo_fast` | `{2e-4, 4e-4, 8e-4, 1.5e-3}` | `betas=(0.9, 0.95)`, `alpha=0.25`, `eps=1e-6`, grafting ON, `q=4, k=8, q_ref=25`, `wd=0.1`, `aux_lr=adamw_aux` |
| **5** | **K-FAC** | `kfac_fast` | `{1e-3, 3e-3, 1e-2, 3e-2}` | `betas=(0.9, 0.95)`, `damping_mode="relative"`, `rel_damping=0.01`, `kl_clip=1e-2` (cosine), `wd=0.01`, `S=256, k=4, q_ref=25`, `aux_lr=adamw_aux` |

#### Stage 2B: Targeted Secondary-Knob & Exact-Variant Parity (`6 runs × ~85 s ≈ 8.5 min`)
1. **`adamw` (1 run):** Test decoupled `aux_lr = 1.2e-3` (for `d_emb=1536`) or `wd = 0.05` at $\eta^*_{\text{adamw}}$.
2. **`muon` (2 runs):** Test `ns_mode = "polar_express"` and `wd = 0.05` (or `scale_mode = "sqrt_ratio"`) at $\eta^*_{\text{muon}}$.
3. **`okls_fast` (2 runs):** Test `(k=16 vs k=8)` and `wd = 0.01` vs `0.0303` (crucial because `2,500–4,500` steps amplifies AdamC cumulative weight decay!).
4. **`okls_cans` (1 run):** Verify LR parity at `1.0× η*_okls` (and confirm whether `okls_cans` prefers `bs=64` if `B* = bs=32`!).

**Stage 2 Total:** `26 runs ≈ 36.8 min` (plus `~1–3 min` if any boundary extension fires).

### Stage 3: Exact Iso-Time (`521.8 s`) Full Showdown (`~55 min` Core / `~74 min` w/ Runner-Up)
Every Stage 3 run targets **`train_wall_clock_s = 521.8 s` (±1.5%)** via calibrated $N_{\text{steps}}$ so 100% of the cosine schedule completes cleanly right at `521.8 s`, with **`--ema-decays 0.985,0.99,0.995`**, `--min-lr-ratio 0.05`, `eval_every = N_steps // 10`, position-bucketed final val loss (`[0:256, 256:512, 512:1024]`), and full **`--eval-downstream`** (WikiText-103 PPL, LAMBADA Acc/PPL, HellaSwag Acc Norm — ~4 s, strictly outside `521.8 s`):

| # | Run Name | Architecture | Optimizer | Est. Wall Time (incl. eval) | Role in Showdown |
|---:|---|---|---|---:|---|
| **1** | `d4096_full_adamw` | `Arch #1` (`608M`) | `adamw` (tuned) | `~9.1 min` | Tuned first-order `d=4096` baseline |
| **2** | `d4096_full_muon` | `Arch #1` (`608M`) | `muon` (tuned) | `~9.1 min` | Strong spectral baseline (`d=4096` vs `d=1536` Muon `3.1014`) |
| **3** | `d4096_full_okls_fast` | `Arch #1` (`608M`) | `okls_fast` *(upgraded `k/exact_cov`)* | `~9.2 min` | **Primary Contender:** zero-staleness $O(r^2)$ *"It Cancels"* + max steps in `521.8 s` |
| **4** | `d4096_full_okls_cans` | `Arch #1` (`608M`) | `okls_cans (T=1)` (tuned) | `~9.2 min` | **Direct Leader Rematch:** exact same optimizer as `d=1536` leader (`3.0725`) |
| **5** | `d4096_full_shampoo_fast` | `Arch #1` (`608M`) | `shampoo_fast (T=1)` (tuned) | `~9.2 min` | Fast *"It Cancels"* Shampoo at `d=4096` |
| **6** | `d4096_full_kfac_fast` | `Arch #1` (`608M`) | `kfac_fast (T=1)` (tuned) | `~9.2 min` | Fast *"It Cancels"* K-FAC at `d=4096` (`L=4..8` tests shallower Fisher conditioning!) |
| **7** | `d4096_alt_okls_fast` *(Runner-Up)* | `Arch #2` (`608M`) | Top 2nd-order opt (`okls_fast`/`cans`) | `~9.2 min` | Validates whether `Arch #2` overtakes `Arch #1` at full `521.8 s` horizon! |
| **8** | `d4096_alt_muon` *(Runner-Up)* | `Arch #2` (`608M`) | `muon` (tuned) | `~9.1 min` | Cross-architecture Muon verification on `Arch #2` |

- **Core 6-Way Showdown (`#1–#6`):** **`~55.0 min`**
- **Full 8-Run Showdown (`#1–#8`, incl. Runner-Up Arch):** **`~73.3 min`**
- **Headline Evaluation Metrics (`results/d4096_comparison_table.md`):**
  - Primary: **Final EMA `val_loss` / PPL** & **Raw `val_loss` / PPL** at `t = 521.8 s` vs. `d=1536` Leader (**`3.0725`**) and `d=1536` Muon (`3.1014`).
  - Secondary: **WikiText-103 PPL** (`< 34.19`), **LAMBADA Acc** (`> 23.68%`), **HellaSwag Acc Norm** (`> 30.50%`), **Long-Context $\Delta_{\text{long}}$**, **True Steady Throughput (`M tok/s`, `TF/GPU`)**, **Exact Steps & Tokens Seen in `521.8 s`**, **`p95 / p50` Jitter**, and **Peak VRAM (GiB)**.
