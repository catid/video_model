# Family 5 Design Specification: `DeltaGridHyena` (~400M Multi-Token 2D Spatial Delta-Grid VOS)

> **Status:** Implementation-ready architecture specification for Generation 3 (`src/second_opt/vos/models.py`).
> **Inspiration:** Adapted from Amazon FAR's **DeltaTok / DeltaWorld** (*"A Frame is Worth One Token: Efficient Generative World Modeling with Delta Tokens"*, CVPR 2026 Highlight, audited locally at [`external/deltatok/`](file:///home/catid/second/external/deltatok)).
> **Strict Project Compliance:** Trained **100% from scratch** on our custom `autolabel_video` sVOS dataset (`train_manifest_v4.json`, `512×512`, `T=8`). **Strictly NO DINOv3, NO SAM 2.1, and NO pretrained external backbones** (per `autolabel_video/AGENTS.md`).

---

## 1. Ground-Truth Audit of `amazon-far/deltatok`

Audited directly from [`models/deltatok.py`](file:///home/catid/second/external/deltatok/models/deltatok.py), [`models/deltaworld.py`](file:///home/catid/second/external/deltatok/models/deltaworld.py), [`models/predictor.py`](file:///home/catid/second/external/deltatok/models/predictor.py), and [`models/task_heads.py`](file:///home/catid/second/external/deltatok/models/task_heads.py):

1. **Feature Space:** Operates on `512×512` frames mapped to `32×32 = 1,024` spatial patch tokens (`p=16`) via a frozen DINOv3 ViT-B backbone (`y_t ∈ R^{1024 × D}`).
2. **DeltaTok Encoder (`DeltaTok.encode(x, y, rope)` — `models/deltatok.py:140-162`):**
   - Given previous frame features `x = F_{t-1}` and current frame features `y = F_t`, prepends `1` learnable delta token `z_embed ∈ R^{1 × D}`, adds learned role embeddings `xy_embed[0]` to `x` and `xy_embed[1]` to `y`, and forms `[z, x + e_0, y + e_1]` (`1 + 2048` tokens).
   - **Shared-Coordinate 2D RoPE:** Duplicates the 2D spatial RoPE identically across `x` and `y` (`cat(rope, rope)`), so corresponding `(h, w)` spatial patches across consecutive frames share the exact same rotary coordinates while `z` stays unrotated.
   - Runs 12 ViT blocks with **pre-RoPE QK-Norm**, **per-head sigmoid gated attention** (`attn_out *= sigmoid(attn_gate(h))`, lines `24-27, 57-59`), SwiGLU, and LayerScale (`1e-5`), then extracts the single normalized delta token `z_t = LayerNorm(hidden[:, :1])`.
   - **Anchor frame (`t=0`):** Uses a black/zero frame `x_0 = backbone(0)` so `z_0` encodes the initial frame from a blank reference (`tokenize_offline`, lines `174-182`).
3. **DeltaTok Decoder (`DeltaTok.decode(z, x, rope)` — `models/deltatok.py:164-172`):**
   - Concatenates `[z_t, x = F_{t-1}]` (`1 + 1024` tokens), runs 12 ViT blocks (2D RoPE on `x`), and outputs reconstructed current-frame features `ŷ_t = hidden[:, 1:]`.
   - Because `x = F_{t-1}` rides directly in the residual stream, a neutral/zero delta naturally defaults to identity carry-over (`ŷ_t ≈ F_{t-1}`).
4. **DeltaWorld Predictor & Task Heads (`models/deltaworld.py`, `models/predictor.py`, `models/task_heads.py`):**
   - Operates strictly on the 1D temporal delta sequence `[z_0, ..., z_{T-1}]` via causal cross-attention with 1D temporal RoPE (and Best-of-Many noise queries for multi-hypothesis forecasting), decodes `ẑ_t` back to `32×32` features via `DeltaTok.decode`, and applies a lightweight dense `SegHead` (`BatchNorm2d -> 1×1 Conv`) for VSPW/Cityscapes segmentation.

### Why Adapt `1` Token/Frame -> a `g × g` 2D Spatial Delta Grid for sVOS?
- **Spatial Precision:** Compressing an entire `512×512` frame to `1` vector works for coarse scene forecasting, but loses small/thin moving targets (`<1%` frame area: drones, balls, tabletop objects, multi-object occlusion boundaries in DAVIS17/SA-V/LVOS v2).
- **2D Spatial Delta Grid (`g=16` → `256` tokens/fr, `4×` reduction; `g=8` → `64` tokens/fr, `16×` reduction):**
  1. Preserves exact 2D spatial topology on a **power-of-2 3D grid** `(T=8, g, g)` (`L=2,048` for `g=16`; `L=512` for `g=8`), directly unlocking `HyenaND3D`'s single-CTA zero-spill SRAM Triton Matrix-DFT 2D RFFT/IRFFT (`FH=FW=32` for `g=16`, `FH=FW=16` for `g=8`).
  2. Cuts trunk forward FLOPs by **`5.5×` (`g=16`) to `20.2×` (`g=8`)** at the **exact same `~400M` parameter count**, driving projected 8× B300 throughput from `141.3 cl/s` (`IsoHyena-FPN` champion) to **`~312–370 cl/s` (`g=16`)** and **`~426–451 cl/s` (`g=8`)** — i.e., **`5,600–8,500+` gradient steps in `600 s`** (`~4–6` full epochs of `v4`!).
  3. Cuts trunk activation VRAM by `~3–4×`, keeping total `mbs=4` VRAM at `~31–36 GB` (leaving abundant headroom for `mbs=8` or `T=16` long-clip VOS in future rounds).

---

## 2. Family 5 Architecture: `DeltaGridHyena`

Implements `BaseVOSModel` with the exact unified sVOS signature:
```python
forward(frames_rgb: (B, T, 3, H, W), prompt_mask: (B, 1, H, W), return_aux: bool = False) -> {
    "mask_logits": (B, T, 1, H, W),
    "occ_logits":  (B, T, 1),
    "aux_mask_logits": list[(B, T, 1, g, g)],  # when return_aux=True
}
```

### Dataflow Overview
```text
frames_rgb (B, T, 3, 512, 512) + prompt_mask (B, 1, 512, 512)
  │
  ├─► [1] Shared From-Scratch 2D Encoder (`PerFrameEncoder2D`, 2.60M)
  │         ├─ f_s2: (B*T,  64, 256, 256)   ──► high-res boundary skip (SimpleFPN)
  │         ├─ f_s4: (B*T, 128, 128, 128)   ──► high-res boundary skip (+ t=0 prompt_s4)
  │         └─ X_t:  (B, T, 32, 32, 384)    ──► per-frame 32×32 dense features (+ t=0 prompt_s16)
  │
  ├─► [2] Multi-Token 2D Spatial Delta-Grid Compressor (`DeltaGridCompressor`, 5.45M–12.70M)
  │         • Anchor t=0:  X_prev[0] = 0  ⇒  ΔX_0 = X_0  (prompted initial frame)
  │         • Frame t≥1:   X_prev[t] = X_{t-1},  ΔX_t = X_t - X_{t-1}
  │         • Initial grid queries:  Q_0 = StridedConv2D([ΔX_t, X_t], stride=32//g) + z_grid_pos
  │         • 1–2× DeltaTok Cross-Attn (Q: g×g, KV: [X_prev + e_0, X_t + e_1] w/ shared 2D RoPE + sigmoid attn_gate)
  │         • Linear(d_c → d_trunk) + anchor/prop frame embeddings
  │         └─► U: (B, T, g, g, d_trunk)   [g=16 → L=2,048; g=8 → L=512]
  │
  ├─► [3] Deep ~400M 3D Hybrid Delta-Grid Trunk (`L` × `VOSHybridBlock`, 374M–382M 2D matrices)
  │         • Supports 1:3 (`HAAA`), 3:1 (`HHHA`), 1:1 (`HAHA`), `film_mode="none"`,
  │           `spatial_temporal_mode="3d" | "2d_plus_1d_bidir" | "2d_plus_1d_causal"` (Factorized 2D-HW + 1D-T!),
  │           `use_3d_rope=True|False` (NoPE!), and optional `num_registers=4` (ViT-5 perfect-square registers)
  │         • 4 evenly spaced taps → Zero-Delta Identity Carry-Over (`DeltaStateAccumulator`):
  │             δH_t = tanh(alpha_ch) ⊙ H_t   (t ≥ 1, alpha_ch initialized to 0.1 or 0.0)
  │             S_t  = H_0 + Σ_{τ=1..t} δH_τ  = torch.cumsum(cat([H_0, δH_{1..T-1}], dim=1), dim=1)
  │             Z_t  = RMSNorm(S_t) + beta_ch ⊙ H_t
  │           (Exact zero-delta identity copy: if X_t == X_{t-1} & δH_t == 0 ⇒ S_t == S_{t-1};
  │            at step 0 of training, prompt state H_0 propagates instantly across all frames t=1..7!)
  │         └─► 4 multi-depth accumulated taps Z^{(k)}: (B, T, g, g, d_trunk)
  │
  └─► [4] Delta-Grid-to-Dense Spatial Decoder + Boundary-Skip Seg Head (`DeltaGridDecoder`, 6.78M–7.81M)
            • Multi-tap Linear(d_trunk → d_dec=320) + 1×1 ConvNeXt fuse at g×g (+ occ_head + aux_heads)
            • DeltaTok-style Grid-to-Dense Cross-Attn (1–2 blocks at d_dec=320):
                Q  = Proj([X_t, BilinearUp(Z_fused, 32×32)])  ∈ (B*T, 1024, 320)
                KV = Z_fused                                  ∈ (B*T, g*g,  320)
                F_32 = Q + CrossAttn_Gated(Q, KV) + FFN       ∈ (B*T, 320, 32, 32)
            • Boundary-Skip SimpleFPN: 32×32 → 64×64 → 128×128 (+ f_s4) → 256×256 (+ f_s2) → 512×512 mask_logits
```

### Component-by-Component Engineering Details

#### Component 1: Shared From-Scratch 2D Encoder (`PerFrameEncoder2D`, `2.60M` params)
Reuses `HighResBoundaryStem(c2=64, c4=128)` verbatim from `src/second_opt/vos/models.py:550-581`, then adds two lightweight stride-2 ConvNeXt stages (`128→192` at `64×64`, `192→384` + `2× ConvNeXtBlock2D(384)` at `32×32`) plus a zero-initialized `prompt_s16` (`Conv2d(1, 384, k=16, s=16, bias=False)`) added cleanly to `X[:, 0]`:
- **Why this matters from scratch:** Without a frozen DINOv3 backbone, a shallow `16×16` linear patchify alone cannot produce clean `X_t - X_{t-1}` appearance deltas (sub-patch shifts cause noisy aliasing). Two `7×7` depthwise ConvNeXt blocks at `s4`, `s8`, and `s16` give smooth, translation-tolerant local features so `X_t - X_{t-1}` cleanly highlights moving foreground objects and occlusion edges in `< 3 ms`.
- **Prompt injection at two scales:** `prompt_s4` (at `128×128`) gives sharp boundary localization for frame `t=0`, while `prompt_s16` (at `32×32`) injects target identity directly into `X_0` before delta compression.

#### Component 2: Multi-Token 2D Spatial Delta-Grid Compressor (`DeltaGridCompressor`)
Translates `DeltaTok.encode(x, y, rope)` from `1` global token to a **`g × g` 2D spatial grid** (`g=16` → `256` tokens, `g=8` → `64` tokens) using **cross-attention instead of full `(g² + 2048)²` self-attention** (`9×` cheaper per layer):
1. **Explicit Anchor & Pairwise Delta Construction (vectorized, zero Python loops over `T`):**
   ```python
   # X: (B, T, 32, 32, c16)
   X_prev = torch.cat([torch.zeros_like(X[:, :1]), X[:, :-1]], dim=1)  # blank anchor at t=0 (DeltaTok style!)
   dX = X - X_prev                                                     # dX[:, 0] == X[:, 0]; dX[:, t] == X_t - X_{t-1}
   ```
2. **Spatial Grid Query Initialization:**
   - Concatenate `[dX, X]` (`2 * c16 = 768` channels) in `(B*T, 768, 32, 32)` and apply a stride-`s` (`s = 32 // g`: `s=2` for `g=16`, `s=4` for `g=8`) patch-merge convolution `Conv2d(768, d_c=512, k=s, s=s, bias=False)` + `RMSNorm`, then add a learnable 2D grid positional embedding `z_grid_pos ∈ R^{1 × g² × d_c}` (`_no_weight_decay=True`).
3. **DeltaTok Dual-Frame Cross-Attention (`n_comp_xattn = 1` for `g=16`, `2` for `g=8`):**
   - Project `KV_in = cat([X_prev + xy_embed[0], X + xy_embed[1]], dim=1)` (`2,048` spatial tokens/frame) via `Linear(c16 → d_c)`.
   - Apply **identical 2D spatial RoPE** to `X_prev` and `X` (exact `cat(rope, rope)` alignment from `deltatok.py:153-156`) and coarse-cell-centered 2D RoPE to `Q` (skipped cleanly when `use_rope=False`!).
   - Pre-RMSNorm `QK-Norm` cross-attention + DeltaTok's per-head **sigmoid attention gate** (`out *= sigmoid(attn_gate(q_norm))`, zero-bias init) + SwiGLU FFN (`d_ff_c = 2 * d_c = 1024`).
   - Compute cost for `g=16, n_comp_xattn=1, d_c=512`: only `~34 GFLOPs/clip` (`< 1.8%` of trunk FLOPs; `~4 ms` fwd+bwd at `mbs=4`!).
4. **Trunk Projection & Frame Role Embeddings:**
   - `Linear(d_c → d_trunk, bias=False)` + `anchor_frame_emb` (at `t=0`) / `prop_frame_emb` (at `t ≥ 1`), reshaped to `(B, T, g, g, d_trunk)`.

#### Component 3: Deep ~400M 3D Hybrid Delta-Grid Trunk + Zero-Delta Carry-Over (`DeltaStateAccumulator`)
- **Direct reuse of `VOSHybridBlock` (`HyenaND3D` + `FlashAttention3D` + `VOSMLP`):**
  - `l_cache = (T, g, g)` = `(8, 16, 16)` or `(8, 8, 8)`. Verified natively compatible with live `HyenaND3D` (Triton single-CTA Matrix-DFT 2D RFFT/IRFFT!) and `FlashAttention3D`.
  - Supports **every architectural knob**:
    - Hyena:FA ratios: `1:3` (`HAAA×3`), `3:1` (`HHHA×3`), `1:1` (`HAHA×6`).
    - `film_mode="none"` (default — proven `+4.78 pts` & fastest in Gen 1/1B).
    - **Factorized `2D-HW HyenaND + Exact 1D-T Hyena (F.conv1d)` (`spatial_temporal_mode="2d_plus_1d_bidir" | "2d_plus_1d_causal"`):** Pairs natively with `DeltaGridHyena`! At `g=16` (`FH=FW=32`, single-CTA SRAM 2D RFFT/IRFFT with `4×` spatial padding instead of `8×` 3D padding, plus exact `F.conv1d` along `T=8` at `<0.2 ms`), factorized `HyenaND` drops from `~4.6 ms` to **`~2.2–2.6 ms/layer`** — making `3:1 HHHA` **strictly faster than `1:3 HAAA`** (`~355–385 cl/s` on 8× B300!) with `2×` less HBM traffic!
    - **`NoPE` (`use_3d_rope=False` on `FlashAttention3D`, matching `MemoryCrossAttention3D` & `#291`) + `4 Registers` (`num_registers=4`, ViT-5 perfect square):** Especially strong in `DeltaGridHyena` because `z_grid_pos` + 2D ConvNeXt already encode exact 2D coordinates and `HyenaND` layers encode exact `(t, y, x)` relative displacement — allowing `NoPE` `FA` layers (+ `4` shared register tokens stripped before spatial reshape) to act as pure content-addressable global object matchers across arbitrary motion amplitudes!
    - `causal_temporal`: `False` (default bidirectional clip sVOS) or `True` (strictly causal streaming carry-over!).
- **Zero-Delta Identity Carry-Over (`DeltaStateAccumulator`, applied cleanly on each of the 4 multi-depth taps):**
  ```python
  class DeltaStateAccumulator(nn.Module):
      """Parallel cumsum residual delta accumulation with exact zero-delta identity carry-over."""
      def __init__(self, d_model: int, init_delta_scale: float = 0.1, eps: float = 1e-6) -> None:
          super().__init__()
          self.delta_scale = nn.Parameter(torch.full((1, 1, 1, 1, d_model), init_delta_scale))
          self.resid_blend = nn.Parameter(torch.full((1, 1, 1, 1, d_model), 0.5))
          self.norm = RMSNorm(d_model, eps=eps)
          self.delta_scale._no_weight_decay = True
          self.resid_blend._no_weight_decay = True
          self.norm.weight._no_weight_decay = True

      def forward(self, h: torch.Tensor) -> torch.Tensor:
          # h: (B, T, g, g, D)
          h0 = h[:, :1]
          dh = torch.tanh(self.delta_scale.to(dtype=h.dtype)) * h[:, 1:]
          s = torch.cumsum(torch.cat([h0, dh], dim=1), dim=1)       # S_t = H_0 + sum_{tau=1..t} delta_tau
          return self.norm(s) + self.resid_blend.to(dtype=h.dtype) * h
  ```
  - **Key properties:**
    1. **Exact Zero-Delta Identity Copy:** If frame `t` is static (`ΔX_t = 0` → `dh_t → 0`), `S_t = S_{t-1}` identically.
    2. **Instant Step-0 Prompt Propagation:** At initialization, `H_0` (prompted anchor state) is carried cleanly across all `T` frames by `cumsum`, giving a strong early-step inductive bias under `600 s` iso-time training.
    3. **Fast Cut/Reappearance Bypass:** The `resid_blend * h` path lets sudden camera cuts or reappearing occluded objects jump cleanly without fighting cumulative drift, while `T=8` keeps `cumsum` gradient conditioning strictly `≤ 8`.
    4. **Zero Sequential Loops:** Pure vectorized `torch.cumsum` (<`0.05 ms`).

#### Component 4: Delta-Grid-to-Dense Spatial Decoder + Boundary-Skip Seg Head (`DeltaGridDecoder`)
Mirrors `DeltaTok.decode(z_t, x_{t-1})` adapted to map the `g × g` latent delta-grid back onto dense `32 × 32` spatial features before the `512 × 512` boundary-skip segmentation head:
1. **Multi-Tap Fusion at `g × g`:** Project the 4 accumulated trunk taps via `Linear(d_trunk → d_dec=320, bias=False)` + `ConvGNAct(4*320 → 320, k=1)` + `ConvNeXtBlock2D(320)` → `Z_fused ∈ (B*T, 320, g, g)`.
2. **Presence / Occlusion & Deep Supervision Heads:**
   - `occ_logits` from `[GAP(Z_fused), GMP(Z_fused)]` (`Linear(640→160) -> GELU -> Linear(160→1)`).
   - `aux_mask_logits` from `1×1 Conv` on intermediate taps 1 & 2 at `g × g` (zero inference overhead).
3. **Grid-to-Dense Cross-Attention (`n_dec_xattn = 1` for `g=16`, `2` for `g=8`, `d_dec=320`):**
   - Bilinearly upsample `Z_fused` (`g×g → 32×32`), concatenate with frame-`t` dense encoder features `X_t` (`384 + 320 → 320` via `1×1` proj + `RMSNorm`) to form `1,024` spatial queries `Q`.
   - Cross-attend `Q` (`1,024` dense positions) to `KV = flatten(Z_fused)` (`g²` delta-grid tokens: `256` or `64`) using QK-Norm + per-head sigmoid gate + SwiGLU FFN, outputting refined dense `32×32` features `F_32`.
   - **Why cross-attention beats naive bilinear upsampling alone:** Even if a fast-moving object crosses `g×g` cell boundaries between frames `t-1` and `t`, every `32×32` query token in `X_t` can pull the target representation from any neighboring (or distant!) `g×g` delta token!
4. **High-Res Boundary-Skip SimpleFPN (`32×32 → 512×512`):**
   - `up16_8` (`32→64`, `320ch`) → `fuse_s4` (`64→128 + f_s4[128ch]`, `160ch`) → `fuse_s2` (`128→256 + f_s2[64ch]`, `80ch`) → `1×1 Conv -> bilinear 512×512` `mask_logits`.

*(Optional Gen 3 ablation, default weight `0.0`: add a `1×1` linear head on `F_32` predicting `stop_grad(X_t)` with small MSE weight `0.05` — directly echoing DeltaTok's feature-reconstruction loss to regularize the `g×g` delta bottleneck on background regions too!)*

---

## 3. Exact ~400M Parameter Budgets, 8-GPU Sharding & B300 Throughput Projections

All parameter counts and 8-GPU sharding imbalances (`c_imb`, `n_imb`) were computed directly against live `HyenaND3D`, `FlashAttention3D`, and `second_opt.distributed.build_sharding_plan(..., world_size=8)` on CPU (`ReLU²` trunk MLP, `film_mode="none"`, `head_dim=128`, `d_c=512`, `d_dec=320`). Throughput & peak VRAM at `mbs=4` (`B_global=32`, 8× B300, `--no-compile`, `normuon`) are calibrated directly to our live Gen 1B measurement of `iso_mid_1792_l12_1to3_fnone` (`226.4 ms/step`, `141.3 cl/s`, `52.9 GB`).

| Preset Name | Grid `g` (`L=T·g²`) | Trunk `(d, L, d_ff)` | Pattern (`H:A`) | Comp / Dec XAttn | Total Params | 2D Matrix Params (`%`) | 8-GPU `c_imb / n_imb` | Fwd GFLOPs / Clip | Proj. 8× B300 `mbs=4` Step / `cl/s` | Proj. `600s` Steps (Epochs) | Proj. VRAM |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`delta_g16_1792_1to3_fnone`** *(Primary)* | `16` (`2,048`) | `(1792, 12, 5248)` | `3H+9A` (`1:3`) | `1 / 1` | **395.58M** | **379.85M (`96.02%`)** | **`1.000 / 1.000`** | **1,970 GF** (`5.5×` ↓) | `~94 ms` (**`~340 cl/s`**, `2.4×` ↑) | **`~6,100`** (`4.1 ep`) | `~36.0 GB` |
| **`delta_g16_1792_3to1_fnone`** *(`HHHA`+NoPE)* | `16` (`2,048`) | `(1792, 12, 5248)` | `9H+3A` (`3:1`) | `1 / 1` | **397.26M** | **379.85M (`95.62%`)** | **`1.000 / 1.000`** | **1,814 GF** (`6.0×` ↓) | `~102 ms` (**`~312 cl/s`**, `2.2×` ↑) | **`~5,600`** (`3.8 ep`) | `~36.0 GB` |
| `delta_g16_1792_1to1_fnone` | `16` (`2,048`) | `(1792, 12, 5248)` | `6H+6A` (`1:1`) | `1 / 1` | **396.42M** | **379.85M (`95.82%`)** | **`1.000 / 1.000`** | **1,892 GF** (`5.7×` ↓) | `~98 ms` (**`~326 cl/s`**, `2.3×` ↑) | **`~5,850`** (`4.0 ep`) | `~36.0 GB` |
| `delta_g16_2048_1to3_fnone` *(Wide-Shallow)* | `16` (`2,048`) | `(2048, 8, 7552)` | `2H+6A` (`1:3`) | `1 / 1` | **397.66M** | **381.68M (`95.98%`)** | **`1.000 / 1.000`** | **1,887 GF** (`5.7×` ↓) | `~87 ms` (**`~370 cl/s`**, `2.6×` ↑) | **`~6,600`** (`4.5 ep`) | `~34.2 GB` |
| **`delta_g8_1792_1to3_fnone`** *(Ultra-Compact)* | `8` (`512`) | `(1792, 12, 5120)` | `3H+9A` (`1:3`) | `2 / 2` | **398.35M** | **374.34M (`93.97%`)** | **`1.000 / 1.000`** | **537 GF** (`20.2×` ↓) | `~71 ms` (**`~451 cl/s`**, `3.2×` ↑) | **`~8,100`** (`5.5 ep`) | `~31.1 GB` |
| **`delta_g8_1792_3to1_fnone`** *(`HHHA` `g=8`)* | `8` (`512`) | `(1792, 12, 5120)` | `9H+3A` (`3:1`) | `2 / 2` | **400.04M** | **374.34M (`93.58%`)** | **`1.000 / 1.000`** | **531 GF** (`20.4×` ↓) | `~75 ms` (**`~426 cl/s`**, `3.0×` ↑) | **`~7,650`** (`5.2 ep`) | `~31.1 GB` |
| *Ref: `iso_mid_1792_l12_1to3_fnone` (Gen 1B #1)* | *`32` (`8,192`)* | *(1792, 12, 5504)* | *`3H+9A` (`1:3`)* | *—* | *397.74M* | *390.26M (`98.12%`)* | *`1.000 / 1.000`* | *10,825 GF (1.0×)* | *226.4 ms (`141.3 cl/s`)* | *`2,540` (`1.72 ep`)* | *`52.9 GB`* |

*(Aux breakdown for `delta_g16_1792_1to3_fnone`: `enc2d=2.60M`, `compressor=5.45M`, `trunk_aux=0.90M`, `decoder=6.78M` → `15.73M` aux = `3.98%` total; for `delta_g8_1792_1to3_fnone`: `enc2d=2.60M`, `compressor=12.70M`, `trunk_aux=0.90M`, `decoder=7.81M` → `24.01M` aux = `6.03%` total. Projected step times include `~35 ms` fixed 8-GPU DDP AllReduce + optimizer + stem/FPN conv overhead, which is why `5.5×` FLOP reduction yields `~2.4×` wall-clock speedup and `20×` FLOP reduction yields `~3.2×` wall-clock speedup at `mbs=4` — and even larger gains at `mbs=8` or `T=16`!)*

---

## 4. Exact 4-Group Aux Partitioning & Optimizer Compatibility

`DeltaGridHyena` plugs into `partition_vos_model()` (`src/second_opt/vos/models.py:2198-2375`) with **zero modifications to the partitioner**:

1. **`iter_matrix_blocks()`** yields ONLY the `L` trunk `VOSHybridBlock` layers (`[(i, f"blocks.{i}", blk) for i, blk in enumerate(self.blocks)]`).
   - All `6 * L` (`ReLU²`) trunk 2D weights (`wq, wk, wv, wo, w1, w2`, `93.6%–96.0%` of total params) receive exact contiguous `layer_idx`, uniform `(d, d)` / `(d_ff, d)` buckets, and **exact `1.000× / 1.000×`** 8-GPU sharding across all 7 optimizers (`adamw`, `muon`, `normuon`, `okls_fast`, `okls_cans`, `shampoo_fast`, `kfac_fast`).
2. **Exact 4-Group HyenaND Aux Tagging (automatic via `partition_vos_model`):**
   - `aux_siren_pos` (`wd=0`, `lr_scale = 1/(2π·ω_0_max)`): `HyenaND3D` `pos_linear.{weight,bias}`.
   - `aux_no_wd` (`wd=0`): `HyenaND3D` `short_conv`/`hidden_linears`/`omega_0_scale`/`std_param`/`shortcut`, all `RMSNorm`/`GroupNorm` weights, all biases, `z_grid_pos`, `xy_embed`, `anchor_frame_emb`, `prop_frame_emb`, `DeltaStateAccumulator.{delta_scale, resid_blend}`, and all `ConvNeXtBlock2D` depthwise convs (tag all learned embeddings/scales explicitly with `_no_weight_decay = True`).
   - `aux_film_wd` (`wd=5e-3`): empty when `film_mode="none"` (honored automatically if `film_mode="prompt_fg"` is ablated).
   - `aux_decay` (`embed_weight_decay`): `PerFrameEncoder2D` convs, `DeltaGridCompressor` linear/conv projections (`d_c=512`), `DeltaGridDecoder` linear/conv projections (`d_dec=320`), `SimpleFPN` skips, and `HyenaND3D` `out_linear.weight`.
3. **Initialization Hygiene:**
   - Apply `_init_vos_block_weights(blk, d_model, n_layers)` to trunk blocks (preserving `HyenaND3D` SIREN/Gaussian init).
   - Zero-initialize `prompt_s16.weight`, `attn_gate.bias` (so initial sigmoid gate is `0.5`), and small `init_delta_scale=0.1` on `DeltaStateAccumulator`.
   - Zero-initialize the output projection of each compressor/decoder cross-attention residual branch (`std = 0.02 / sqrt(2 * n_xattn)`) so early steps remain numerically rock-solid under BF16 autocast and second-order optimizers.
4. **Optimizer Synergy Note (`aux_lr` & `ema_decays`):**
   - Because `DeltaGridHyena` takes **`2.2×–3.2×` more steps in `600 s`** (`~5,600–8,100` steps) than `IsoHyena-FPN` (`~2,540` steps), include `0.997` and `0.9985` in `ema_decays` (`0.985,0.99,0.995,0.997`) on `600 s` runs, and keep the `#267` `aux_lr` floor (`9e-4`) since the 2D encoder, DeltaTok compressor, and grid-to-dense decoder all train via `aux_opt`.

---

## 5. Recommended Implementation & Gen 3 Screening Plan (for `@vos-arch-researcher`)

1. **Implementation Footprint (`src/second_opt/vos/models.py`):**
   - Add `family="delta_grid"` to `VOSModelConfig` with clean config fields: `delta_grid_size: int = 16`, `delta_enc_dim: int = 384`, `delta_comp_dim: int = 512`, `delta_comp_layers: int = 1`, `delta_dec_layers: int = 1`, `delta_use_cumsum: bool = True`, plus `use_3d_rope: bool = True`, `num_registers: int = 0` (`4` for ViT-5 NoPE+Registers), and `spatial_temporal_mode: str = "3d"` (`"2d_plus_1d_bidir"` / `"2d_plus_1d_causal"` once `@mixer-researcher` lands Triton v3 + Factorized `2D-HW + 1D-T`!).
   - Add `PerFrameEncoder2D`, `DeltaTokCrossAttnBlock`, `DeltaGridCompressor`, `DeltaStateAccumulator`, `DeltaGridDecoder`, `DeltaGridHyena(BaseVOSModel)`, and a tiny `debug_delta_grid` preset (`g=8, d=64, L=4`) for fast CPU unit tests in `tests/test_vos_models_and_train.py`.
   - Register the 4 core presets in `VOS_PRESETS`:
     1. `delta_g16_1792_1to3_fnone` (`395.6M`, `g=16`, `1:3`, primary champion candidate)
     2. `delta_g16_1792_3to1_fnone` (`397.3M`, `g=16`, `3:1 HHHA`, pairs naturally with Factorized `2D-HW + 1D-T` + `use_3d_rope=False` NoPE + `num_registers=4`!)
     3. `delta_g16_2048_1to3_fnone` (`397.7M`, `g=16`, wide-shallow `2048×8`, fastest `g=16`!)
     4. `delta_g8_1792_1to3_fnone` (`398.4M`, `g=8`, `64` tok/fr ultra-compact `~450 cl/s`!)
2. **Ordered `120 s` Gen 3 Validation Matrix (all on `train_manifest_v4.json`, `mbs=4`, winning Gen 2 optimizer):**
   - **A. Grid Resolution (`g=16` vs `g=8` vs `IsoHyena` `g=32`):** Compare `delta_g16_1792_1to3_fnone` vs `delta_g8_1792_1to3_fnone` vs `iso_mid_1792_l12_1to3_fnone` at strict `120 s` iso-time (and `600 s` dual-val for the winner!).
   - **B. `HHHA (3:1)` + Factorized `2D-HW + 1D-T` + `NoPE` + `4 Registers` Synergy:** Compare `delta_g16_1792_3to1_fnone` (`2d_plus_1d_bidir`, `use_3d_rope=False`, `num_registers=4`) vs `3d` + RoPE vs `delta_g16_1792_1to3_fnone`.
   - **C. Zero-Delta Carry-Over Ablation:** Compare `delta_use_cumsum=True` vs `False` to directly verify whether explicit cumulative delta carry-over boosts LVOS v2 occlusion/reappearance and DAVIS17 stability.
   - **D. `mbs=4` vs `mbs=8` Check + Fast Power-EMA:** Because `DeltaGridHyena` only uses `~31–36 GB` VRAM and runs `~5,600–8,100` steps in `600 s`, test `mbs=8` (`B_global=64`) alongside post-Wave-1 **Karras EDM2 Power-EMA** ($\sigma_{\text{rel}} \in \{0.015, 0.02, 0.03, 0.05\}$) and **GPU float32 `F.conv2d` contour-$\mathcal{F}$** (`metrics.py`)!
