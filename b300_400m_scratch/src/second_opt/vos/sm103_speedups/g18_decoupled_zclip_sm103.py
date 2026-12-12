#!/usr/bin/env python3
"""Task G18-A (Lane 1): H4-K4 scalar grad-clip hijack diagnostic + opt-in deterministic decoupled 3-bucket ZClip.

Problem. Production ZClip (`ema_clip.FusedGPUZClip`, fed by G14-A's deterministic C++ DDP comm hook) clips with ONE
global ||g||. One parameter with numel <= 16 (a logit scale, a dustbin cosine, a motion-gate log-sigma, a 16-way
`v_resid_logit`, a head bias) whose gradient spikes can own most of that global ||g||^2 and crush the update of all
964M other parameters on that step (`clip_scale = dyn_clip / ||g||`).

Part 1. Diagnostic (`--mode diag`). Runs the real 400M H4-K4 (`HHAAHHAA`, `hyb_norokls_normuon_v3`,
`walnut_fast_stack_v1` up to rung g14, TF32 on) on procedural hard batches (several occluded / look-alike objects,
tiny targets, absent-then-reappearing targets, label-noise high-loss clips). For every training step it records each
parameter's share ||g_p||^2 / ||g||^2 and the coupled versus decoupled ZClip scales. It then runs a synthetic
late-stage stress probe: matrix weights ~8x RMS growth, as after 10k+ Muon steps, and scalar gates shrunk to ~0.005.
It reports the top-20 norm-share params, the full numel <= 16 table, and the 1000x scalar-spike crush.

Part 2. Opt-in decoupled 3-bucket clipping (`decoupled_buckets=True` on G14-A's
`G14DetBF16ZClipCppHookState` / `register_g14_det_cpp_bf16_zclip_comm_hook`). The G14 default path is unchanged:
G14's `KERNELS_SRC` / `HOST_SRC` and its `.so` are byte-identical.
  bucket 0  params with numel > 16 owned by a Muon-family / OKLS optimizer leaf (NorMuon trunk MLP, OKLS attention,
            UnifiedAuxConvNorMuon convs)                                  -> `muon` ZClip -> those leaves' clip_scale
  bucket 1  every other param with numel > 16 (CautiousAdamW aux / norm / embed / GMoE experts) -> `adamw` ZClip
  bucket 2  params with numel <= 16: deterministic elementwise clamp to +-scalar_clip, applied in place to the reduced
            gradient. They are EXCLUDED from the bucket-0 and bucket-1 norms. A non-finite scalar gradient is never
            clamped; it poisons both norms, setting `clip_scale = 0.0` on BOTH buckets and freezing both ZClip EMAs
            (matching coupled `FusedGPUZClip`'s zero-host-sync gradient-zeroing contract `g_eff = 0.0` across all
            optimizer leaves with `0.0 * inf/nan -> 0.0`, preserving 1-CG replay and zero NaN contamination). Any
            non-finite bucket-0 / bucket-1 element likewise poisons BOTH norms.
  The work happens in the SAME post-all-reduce `then()` callback G14 uses, with 0 extra collectives and 2 launches
  per DDP bucket (the same count as G14):
    `g18_unpack_seg_partial_kernel`  BF16 -> FP32 unpack (bit-identical to G14) + scalar clamp + one FP64 partial per
                                     CTA over a fixed chunk table. Every CTA owns one contiguous chunk of ONE class.
    `g18_seg_finish_kernel`          1 CTA, FP64 fixed-order sums of the class-0 and class-1 partials (+ the
                                     bucket-2 poison) -> private Bsq_m[b] / Bsq_a[b] and, for b < 63, the two
                                     ZClips' slot b.
  Buckets >= 63 are folded into slot 63 of each ZClip at consumption time (G14's fold, per side).
  Chunk tables are built from `GradBucket.getParameters()` + `getGradients()` views. The view offsets are validated
  against the bucket buffer: the views must tile `[0, buffer.numel())` exactly, alias the buffer storage and match
  the param numel. Tables are cached per (bucket, buffer ptr, param list). A failed validation sends that bucket
  down the unpack-copy fallback, and the Python side then clips on param subsets. No atomics anywhere.
  Bucket-2 params owned by an AdamW leaf still pass through that leaf's Pass-1 `adamw` clip_scale (one scale per
  leaf). That scale never depends on them, so their effective step is clamp(g) x adamw_scale.

API: `G18DecoupledZClip` (`from_optimizer`, `attach`, `clip(params, hook_state=...)`), `classify_params`,
`load_g18_ext`, `new_cpp_state` / `bind_decoupled_zclip` (used by G14's opt-in branch), `make_hard_batch`, and
the `diag` / `ddp2node` diagnostic modes. Cleanroom `second_opt.*` imports only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import socket
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Iterable, Sequence

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "16")   # AGENTS.md: cap CPU worker pools (<= 16-24)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

_DEFAULT_EXT_DIR = Path(__file__).resolve().parents[4] / ".cache" / "torch_ext_g18"
G18_EXT_DIR = Path(os.environ.get("G18_TORCH_EXT_DIR", str(_DEFAULT_EXT_DIR)))
SCALAR_MAX_NUMEL = 16
CLS_MUON, CLS_ADAMW, CLS_SCALAR = 0, 1, 2
# Default bucket-2 clamp. In the 60-step 400M H4-K4 diagnostic the largest natural |g| over all 24 numel <= 16 params was
# 1.2 (`decoder.s2_convex_up.mask_head_s2.bias`); every other scalar stayed <= 0.16. 2.0 never clamps a natural step,
# and it clamps a 1000x spike on any of the 7 scalars whose gradient can matter (spiked |g| 2.9 - 30).
DEFAULT_SCALAR_CLIP = 2.0

# =============================================================================
# CUDA kernels (pure CUDA; also compiled standalone to PTX for the spill / barrier / atomics audit)
# =============================================================================

G18_KERNELS_SRC = r"""
#include <cuda_bf16.h>
#include <stdint.h>

#define G18_THREADS 256

__device__ __forceinline__ double g18_warp_sum_d(double v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

// bf16_rn(x * inv_ws): bit-identical to the G14 / A5 packs.
extern "C" __global__ void __launch_bounds__(G18_THREADS) g18_pack_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, long long n, float inv_ws) {
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    dst[i] = __float2bfloat16_rn(src[i] * inv_ws);
  }
}

// One CTA per chunk row {lo, hi, cls, 0} (int64), hi - lo <= iters * 256 (iters = chunk_len / 256, a host value).
//   cls 0 / 1: dst = x (exact BF16 -> FP32), partial = sum x^2
//   cls 2    : dst = clamp(x, -clip, clip) for finite x (non-finite x kept as is), partial = sum over non-finite x of
//              x^2 (exactly 0.0 while every scalar is finite; NaN / Inf otherwise -> poisons both norms)
// The loop trip count is the kernel parameter `iters` and the class is applied with selects, so no branch on a loaded
// value ever spans the barrier below. Per-thread fixed index set (FP32 FMA), FP64 shuffle + shared-memory tree, one
// FP64 store per CTA. No atomics.
extern "C" __global__ void __launch_bounds__(G18_THREADS) g18_unpack_seg_partial_kernel(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, const long long* __restrict__ tab,
    double* __restrict__ part, float clip, int iters) {
  __shared__ double smem[G18_THREADS / 32];
  const long long lo = tab[4 * (long long)blockIdx.x];
  const long long hi = tab[4 * (long long)blockIdx.x + 1];
  const bool scal = tab[4 * (long long)blockIdx.x + 2] == 2;
  float acc = 0.0f;
#pragma unroll 4
  for (int k = 0; k < iters; ++k) {
    const long long i = lo + (long long)k * G18_THREADS + (long long)threadIdx.x;
    if (i < hi) {
      const float x = __bfloat162float(src[i]);
      const bool fin = isfinite(x);
      const bool keep = !scal || !fin;
      dst[i] = keep ? x : fminf(fmaxf(x, -clip), clip);
      const float sq = __fmaf_rn(x, x, acc);
      acc = (scal && fin) ? acc : sq;
    }
  }
  double v = g18_warp_sum_d((double)acc);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  double w = (threadIdx.x < G18_THREADS / 32) ? smem[threadIdx.x] : 0.0;
  if (warp == 0) {
    w = g18_warp_sum_d(w);
    if (lane == 0) part[blockIdx.x] = w;
  }
}

// One CTA: FP64 fixed-order class sums of the per-CTA partials.
//   muon  = sum(cls 0) + sum(cls 2 poison)      adamw = sum(cls 1) + sum(cls 2 poison)
// The class sums are taken by selection (never by multiplication). Whole-step parity with the coupled ZClip: if either
// FP32 side sum of this bucket is non-finite, BOTH sides store a quiet NaN (select), so any non-finite gradient element
// zeroes effective gradients on both ZClips (`clip_scale = 0.0`, freezing ZClip EMA via guard_nonfinite),
// matching coupled `FusedGPUZClip`'s single global norm contract.
extern "C" __global__ void __launch_bounds__(G18_THREADS) g18_seg_finish_kernel(
    const double* __restrict__ part, const long long* __restrict__ tab, int n_ctas,
    float* __restrict__ bsq_m, float* __restrict__ bsq_a, float* __restrict__ slot_m, float* __restrict__ slot_a) {
  __shared__ double sm0[G18_THREADS / 32];
  __shared__ double sm1[G18_THREADS / 32];
  double a0 = 0.0, a1 = 0.0;
  for (int i = (int)threadIdx.x; i < n_ctas; i += G18_THREADS) {
    const int c = (int)tab[4 * (long long)i + 2];
    const double v = part[i];
    a0 += (c != 1) ? v : 0.0;
    a1 += (c != 0) ? v : 0.0;
  }
  a0 = g18_warp_sum_d(a0);
  a1 = g18_warp_sum_d(a1);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) {
    sm0[warp] = a0;
    sm1[warp] = a1;
  }
  __syncthreads();
  double v0 = (threadIdx.x < G18_THREADS / 32) ? sm0[threadIdx.x] : 0.0;
  double v1 = (threadIdx.x < G18_THREADS / 32) ? sm1[threadIdx.x] : 0.0;
  if (warp == 0) {
    v0 = g18_warp_sum_d(v0);
    v1 = g18_warp_sum_d(v1);
    if (lane == 0) {
      float s0 = (float)v0, s1 = (float)v1;
      const bool bad = !(isfinite(s0) && isfinite(s1));
      const float qnan = __int_as_float(0x7fc00000);
      s0 = bad ? qnan : s0;
      s1 = bad ? qnan : s1;
      bsq_m[0] = s0;
      bsq_a[0] = s1;
      if (slot_m != nullptr) slot_m[0] = s0;
      if (slot_a != nullptr) slot_a[0] = s1;
    }
  }
}

// One CTA: FP64 fixed-order sum of `vals[lo:hi]` -> float, stored to out0 (G14's fold kernel, verbatim semantics).
extern "C" __global__ void __launch_bounds__(G18_THREADS) g18_fixed_sum_kernel(
    const float* __restrict__ vals, int lo, int hi, float* __restrict__ out0) {
  __shared__ double smem[G18_THREADS / 32];
  double acc = 0.0;
  for (int i = lo + (int)threadIdx.x; i < hi; i += G18_THREADS) acc += (double)vals[i];
  acc = g18_warp_sum_d(acc);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = acc;
  __syncthreads();
  double v = (threadIdx.x < G18_THREADS / 32) ? smem[threadIdx.x] : 0.0;
  if (warp == 0) {
    v = g18_warp_sum_d(v);
    if (lane == 0) out0[0] = (float)v;
  }
}
"""

G18_HOST_SRC = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/core/ivalue_inl.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <torch/csrc/distributed/c10d/comm.hpp>
#include <torch/csrc/distributed/c10d/reducer.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace g18 {

constexpr int kSlots = 64;
constexpr int kStride = 32;
constexpr int kThreads = 256;
constexpr int kMaxCtas = 1184;   // 148 SMs x 8 CTAs x 256 thr
constexpr int kMaxBuckets = 4096;
constexpr int64_t kScalarMaxNumel = 16;
constexpr int64_t kMinChunk = 2048;

inline int pack_ctas(int64_t n) {
  const int64_t per = (int64_t)kThreads * 8;
  int64_t c = (n + per - 1) / per;
  if (c < 1) c = 1;
  if (c > kMaxCtas) c = kMaxCtas;
  return (int)c;
}

// chunk length: a function of the bucket numel only (identical on every rank), multiple of 256, >= 2048
inline int64_t chunk_len(int64_t n) {
  int64_t per = (n + kMaxCtas - 1) / kMaxCtas;
  per = ((per + kThreads - 1) / kThreads) * kThreads;
  return per < kMinChunk ? kMinChunk : per;
}

using Span = std::tuple<int64_t, int64_t, int>;   // (offset, length, cls)

// Validated chunk table {lo, hi, cls, 0} per CTA. The spans must tile [0, n) exactly (zero-length spans are skipped).
// Adjacent same-class spans are merged into segments; every segment is cut into chunk_len(n) chunks.
std::vector<int64_t> make_table(int64_t n, std::vector<Span> spans, std::string* why) {
  std::vector<int64_t> tab;
  if (n <= 0) { *why = "empty bucket"; return tab; }
  spans.erase(std::remove_if(spans.begin(), spans.end(), [](const Span& s) { return std::get<1>(s) == 0; }), spans.end());
  if (spans.empty()) { *why = "no spans"; return tab; }
  std::sort(spans.begin(), spans.end());
  std::vector<Span> segs;
  int64_t pos = 0;
  for (const auto& s : spans) {
    const int64_t o = std::get<0>(s), l = std::get<1>(s);
    const int c = std::get<2>(s);
    if (l < 0 || c < 0 || c > 2) { *why = "bad span"; return tab; }
    if (o != pos) { *why = o < pos ? "overlapping spans" : "gap in spans"; return tab; }
    if (!segs.empty() && std::get<2>(segs.back()) == c) std::get<1>(segs.back()) = o + l;
    else segs.emplace_back(o, o + l, c);
    pos = o + l;
  }
  if (pos != n) { *why = "spans do not cover the bucket"; return tab; }
  const int64_t ch = chunk_len(n);
  for (const auto& s : segs) {
    const int64_t lo = std::get<0>(s), hi = std::get<1>(s);
    for (int64_t a = lo; a < hi; a += ch) {
      tab.push_back(a);
      tab.push_back(std::min(hi, a + ch));
      tab.push_back((int64_t)std::get<2>(s));
      tab.push_back(0);
    }
  }
  return tab;
}

void launch_pack(const at::Tensor& buf, at::Tensor& out, float inv_ws, cudaStream_t s) {
  const int64_t n = buf.numel();
  g18_pack_kernel<<<pack_ctas(n), kThreads, 0, s>>>(
      buf.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (long long)n, inv_ws);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_seg(const at::Tensor& val, at::Tensor& buf, const at::Tensor& tab, at::Tensor& part, int n_ctas, float clip,
                cudaStream_t s) {
  const int iters = (int)(chunk_len(buf.numel()) / kThreads);   // every chunk row spans <= chunk_len(n) elements
  g18_unpack_seg_partial_kernel<<<n_ctas, kThreads, 0, s>>>(
      reinterpret_cast<const __nv_bfloat16*>(val.data_ptr<at::BFloat16>()), buf.data_ptr<float>(),
      reinterpret_cast<const long long*>(tab.data_ptr<int64_t>()), part.data_ptr<double>(), clip, iters);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_finish(const at::Tensor& part, const at::Tensor& tab, int n_ctas, float* bm, float* ba, float* sm, float* sa,
                   cudaStream_t s) {
  g18_seg_finish_kernel<<<1, kThreads, 0, s>>>(part.data_ptr<double>(),
                                               reinterpret_cast<const long long*>(tab.data_ptr<int64_t>()), n_ctas,
                                               bm, ba, sm, sa);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct Plan {
  bool ok = false;
  int64_t n = 0;
  const void* buf_ptr = nullptr;
  std::vector<const c10::TensorImpl*> params;
  at::Tensor tab;            // device int64 [n_ctas * 4]
  int n_ctas = 0;
  int64_t numel_cls[3] = {0, 0, 0};
  int64_t n_params_cls[3] = {0, 0, 0};
  std::string why;
};

struct G18State {
  c10::intrusive_ptr<c10d::ProcessGroup> pg;
  at::Tensor slots[2];        // muon / adamw ZClip (64, 32) float32 slots
  at::Tensor bsq[2];          // (kMaxBuckets,) private per-bucket sums per side
  int64_t expected_trainable_numel = 0;
  int world_size = 1;
  bool accum_norm_enabled = false;
  std::atomic<float> scalar_clip{1.0f};
  std::atomic<int64_t> buckets_accumulated{0};
  std::atomic<int64_t> accum_numel{0};
  std::atomic<int64_t> max_bucket_idx{-1};
  std::atomic<bool> fallback_required{false};
  std::atomic<bool> dirty_gpu_accum{false};
  std::atomic<bool> folded[2];
  std::atomic<int64_t> plan_builds{0};
  std::atomic<int64_t> plan_failures{0};
  std::mutex mu;
  std::unordered_map<size_t, at::Tensor> scratch;
  std::unordered_map<size_t, at::Tensor> parts;
  std::unordered_map<size_t, std::shared_ptr<Plan>> plans;
  std::unordered_set<const c10::TensorImpl*> muon;
  std::vector<at::Tensor> muon_keep;   // keeps the TensorImpl keys alive

  G18State(c10::intrusive_ptr<c10d::ProcessGroup> process_group, int64_t expected, int world_size_override, double clip)
      : pg(std::move(process_group)), expected_trainable_numel(expected) {
    world_size = world_size_override > 0 ? world_size_override : (pg ? pg->getSize() : 1);
    if (world_size < 1) world_size = 1;
    folded[0].store(false);
    folded[1].store(false);
    set_scalar_clip(clip);
  }

  void set_scalar_clip(double c) {
    TORCH_CHECK(std::isfinite(c) && c > 0.0, "scalar_clip must be finite and > 0");
    scalar_clip.store((float)c);
  }

  void set_slots(std::optional<at::Tensor> m, std::optional<at::Tensor> a) {
    std::lock_guard<std::mutex> l(mu);
    const bool hm = m.has_value() && m->defined() && m->numel() > 0;
    const bool ha = a.has_value() && a->defined() && a->numel() > 0;
    TORCH_CHECK(hm == ha, "decoupled ZClip needs both the muon and the adamw slot buffers (or neither)");
    if (!hm) {
      slots[0] = at::Tensor();
      slots[1] = at::Tensor();
      accum_norm_enabled = false;
      return;
    }
    const at::Tensor* ts[2] = {&*m, &*a};
    for (int i = 0; i < 2; ++i) {
      TORCH_CHECK(ts[i]->is_cuda() && ts[i]->scalar_type() == at::kFloat && ts[i]->is_contiguous(),
                  "bucket_sq_buf must be contiguous CUDA float32");
      TORCH_CHECK(ts[i]->numel() >= kSlots * kStride, "bucket_sq_buf too small");
    }
    TORCH_CHECK(m->device() == a->device(), "muon / adamw slot buffers must live on one device");
    TORCH_CHECK(m->data_ptr() != a->data_ptr(), "muon / adamw slot buffers must be distinct");
    for (int i = 0; i < 2; ++i) {
      slots[i] = *ts[i];
      // allocated + zeroed HERE on the caller's (main) stream, never lazily inside a pool-stream callback
      if (!bsq[i].defined() || bsq[i].device() != ts[i]->device()) bsq[i] = at::zeros({kMaxBuckets}, ts[i]->options());
    }
    accum_norm_enabled = true;
  }

  void set_muon_params(std::vector<at::Tensor> ps) {
    std::lock_guard<std::mutex> l(mu);
    muon.clear();
    for (const auto& p : ps) muon.insert(p.unsafeGetTensorImpl());
    muon_keep = std::move(ps);
    plans.clear();   // classes changed: every chunk table is rebuilt at the next hook call
  }

  void reset_step() {
    if (dirty_gpu_accum.exchange(false, std::memory_order_acq_rel)) {
      for (int i = 0; i < 2; ++i)
        if (slots[i].defined()) slots[i].zero_();
    }
    // UNCONDITIONAL (G17-A1 #2 semantics): stale private sums of a bucket that does not fire next step can never be
    // folded into slot 63
    for (int i = 0; i < 2; ++i)
      if (bsq[i].defined()) bsq[i].zero_();
    buckets_accumulated.store(0, std::memory_order_relaxed);
    accum_numel.store(0, std::memory_order_relaxed);
    max_bucket_idx.store(-1, std::memory_order_relaxed);
    folded[0].store(false, std::memory_order_relaxed);
    folded[1].store(false, std::memory_order_relaxed);
    fallback_required.store(false, std::memory_order_relaxed);
  }

  // consumption-time fold of buckets >= 63 into slot 63 of side `side` (bucket-index order), on the CURRENT stream
  void fold_overflow(int side) {
    TORCH_CHECK(side == 0 || side == 1, "side must be 0 (muon) or 1 (adamw)");
    const int64_t mx = max_bucket_idx.load(std::memory_order_acquire);
    if (mx < kSlots - 1 || !accum_norm_enabled || !bsq[side].defined() || !slots[side].defined()) return;
    if (folded[side].exchange(true, std::memory_order_acq_rel)) return;
    c10::cuda::CUDAGuard g(bsq[side].device().index());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(bsq[side].device().index()).stream();
    float* slot63 = slots[side].data_ptr<float>() + (int64_t)(kSlots - 1) * kStride;
    g18_fixed_sum_kernel<<<1, kThreads, 0, s>>>(bsq[side].data_ptr<float>(), kSlots - 1, (int)(mx + 1), slot63);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  at::Tensor get_scratch(size_t b, const at::Tensor& buf) {
    std::lock_guard<std::mutex> l(mu);
    auto it = scratch.find(b);
    if (it != scratch.end() && it->second.numel() == buf.numel() && it->second.device() == buf.device()) return it->second;
    at::Tensor t = at::empty(buf.sizes(), buf.options().dtype(at::kBFloat16));
    scratch[b] = t;
    return t;
  }

  at::Tensor get_part(size_t b, int ctas, const at::Tensor& buf) {
    std::lock_guard<std::mutex> l(mu);
    auto it = parts.find(b);
    if (it != parts.end() && it->second.numel() >= ctas && it->second.device() == buf.device()) return it->second;
    at::Tensor t = at::empty({ctas}, buf.options().dtype(at::kDouble));
    parts[b] = t;
    return t;
  }

  std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> get_targets() {
    std::lock_guard<std::mutex> l(mu);
    return {slots[0], slots[1], bsq[0], bsq[1]};
  }

  // Chunk table for bucket `b`, validated against the bucket buffer; cached per (b, buffer ptr, numel, param list).
  std::shared_ptr<Plan> get_plan(c10d::GradBucket& bucket, const at::Tensor& buf, size_t b) {
    const std::vector<at::Tensor> params = bucket.getParameters();
    std::lock_guard<std::mutex> l(mu);
    auto it = plans.find(b);
    if (it != plans.end()) {
      const auto& p = it->second;
      if (p->n == buf.numel() && p->buf_ptr == buf.data_ptr() && p->params.size() == params.size()) {
        bool same = true;
        for (size_t i = 0; i < params.size() && same; ++i) same = p->params[i] == params[i].unsafeGetTensorImpl();
        if (same) return p;
      }
    }
    auto p = std::make_shared<Plan>();
    p->n = buf.numel();
    p->buf_ptr = buf.data_ptr();
    for (const auto& q : params) p->params.push_back(q.unsafeGetTensorImpl());
    plans[b] = p;
    plan_builds.fetch_add(1, std::memory_order_relaxed);
    auto fail = [&](const std::string& w) {
      p->ok = false;
      p->why = w;
      plan_failures.fetch_add(1, std::memory_order_relaxed);
      return p;
    };
    if (params.empty()) return fail("bucket exposes no parameters");
    const std::vector<at::Tensor> grads = bucket.getGradients();
    if (grads.size() != params.size()) return fail("gradient / parameter count mismatch");
    std::vector<Span> spans;
    spans.reserve(params.size());
    for (size_t i = 0; i < params.size(); ++i) {
      const at::Tensor& g = grads[i];
      if (!g.defined() || !g.storage().is_alias_of(buf.storage())) return fail("gradient view does not alias the bucket");
      const int64_t off = g.storage_offset() - buf.storage_offset();
      const int64_t len = g.numel();
      if (len != params[i].numel()) return fail("gradient view numel != parameter numel");
      if (off < 0 || off + len > p->n) return fail("gradient view outside the bucket buffer");
      if (!g.is_contiguous()) return fail("non-contiguous gradient view");
      const int c = len <= kScalarMaxNumel ? 2 : (muon.count(params[i].unsafeGetTensorImpl()) ? 0 : 1);
      spans.emplace_back(off, len, c);
      p->numel_cls[c] += len;
      p->n_params_cls[c] += 1;
    }
    std::string why;
    std::vector<int64_t> tab = make_table(p->n, spans, &why);
    if (tab.empty()) return fail(why);
    p->n_ctas = (int)(tab.size() / 4);
    // blocking H2D on the hook's current stream (first step / DDP bucket rebuild only); stream order before the
    // all-reduce (NCCL waits on this stream) and therefore before the then() callback that reads it
    at::Tensor cpu = torch::from_blob(tab.data(), {(int64_t)tab.size()}, torch::kInt64).clone();
    p->tab = cpu.to(buf.device());
    p->ok = true;
    return p;
  }

  py::dict plan_info(int64_t b) {
    std::lock_guard<std::mutex> l(mu);
    py::dict d;
    auto it = plans.find((size_t)b);
    if (it == plans.end()) return d;
    const auto& p = it->second;
    d["ok"] = p->ok;
    d["why"] = p->why;
    d["numel"] = p->n;
    d["n_ctas"] = p->n_ctas;
    d["n_params"] = (int64_t)p->params.size();
    d["numel_cls"] = py::make_tuple(p->numel_cls[0], p->numel_cls[1], p->numel_cls[2]);
    d["n_params_cls"] = py::make_tuple(p->n_params_cls[0], p->n_params_cls[1], p->n_params_cls[2]);
    return d;
  }

  std::vector<int64_t> plan_keys() {
    std::lock_guard<std::mutex> l(mu);
    std::vector<int64_t> k;
    for (const auto& kv : plans) k.push_back((int64_t)kv.first);
    std::sort(k.begin(), k.end());
    return k;
  }
};

class G18DecoupledHook : public c10d::CppCommHookInterface<std::shared_ptr<G18State>> {
 public:
  explicit G18DecoupledHook(std::shared_ptr<G18State> st)
      : c10d::CppCommHookInterface<std::shared_ptr<G18State>>(std::move(st)) {}
  ~G18DecoupledHook() override = default;

  c10::intrusive_ptr<c10::ivalue::Future> runHook(c10d::GradBucket& bucket) override {
    at::Tensor buf = bucket.getBuffer();
    const size_t b_idx = bucket.getIndex();
    TORCH_CHECK(b_idx < (size_t)kMaxBuckets, "G18 decoupled hook supports < 4096 DDP buckets");
    const int64_t n = buf.numel();
    const int ws = state_->world_size;
    const bool can_fast = buf.is_cuda() && buf.scalar_type() == at::kFloat && buf.is_contiguous() && n > 0;
    const c10::DeviceIndex dev = buf.is_cuda() ? buf.device().index() : -1;
    at::Tensor compressed;
    std::shared_ptr<Plan> plan;
    if (can_fast) {
      c10::cuda::CUDAGuard g(dev);
      plan = state_->get_plan(bucket, buf, b_idx);
      compressed = state_->get_scratch(b_idx, buf);
      launch_pack(buf, compressed, 1.0f / (float)ws, at::cuda::getCurrentCUDAStream(dev).stream());
    } else {
      compressed = (buf.to(at::kFloat) * (1.0 / (double)ws)).to(at::kBFloat16);
      state_->fallback_required.store(true, std::memory_order_release);
    }
    std::vector<at::Tensor> tensors{compressed};
    c10d::AllreduceOptions opts;
    opts.reduceOp = c10d::ReduceOp::SUM;
    opts.asyncOp = true;
    auto fut = state_->pg->allreduce(tensors, opts)->getFuture();
    auto st = state_;
    using WeakStorage = c10::ivalue::Future::WeakStorage;
    return fut->then(
        [st, buf, compressed, b_idx, n, can_fast, dev, plan](c10::ivalue::Future& parent)
            -> std::tuple<c10::IValue, std::vector<WeakStorage>> {
          const c10::IValue& v = parent.value();
          at::Tensor val;
          if (v.isTensorList()) val = v.toTensorList().get(0);
          else if (v.isList()) val = v.toList().get(0).toTensor();
          else val = v.toTensor();
          const bool can_unpack = can_fast && plan != nullptr && plan->ok && val.is_cuda() && val.device() == buf.device() &&
                                  val.scalar_type() == at::kBFloat16 && val.is_contiguous() && val.numel() == n;
          at::Tensor out = buf;
          if (can_unpack) {
            // `plan->tab` and `part` are read on this callback (pool) stream without record_stream: safe because the
            // callback holds the plan by shared_ptr, `part` lives in the state's per-bucket cache, and DDP's
            // finalize_backward makes the backward stream wait on every bucket future before any bucket rebuild /
            // free. A rebuilt bucket gets a NEW plan (cache key: buffer ptr + param list); old ones die with the lambda.
            c10::cuda::CUDAGuard g(dev);
            cudaStream_t s = at::cuda::getCurrentCUDAStream(dev).stream();
            at::Tensor part = st->get_part(b_idx, plan->n_ctas, buf);
            launch_seg(val, out, plan->tab, part, plan->n_ctas, st->scalar_clip.load(std::memory_order_relaxed), s);
            auto tg = st->get_targets();
            const at::Tensor& sm = std::get<0>(tg);
            const at::Tensor& sa = std::get<1>(tg);
            const at::Tensor& bm = std::get<2>(tg);
            const at::Tensor& ba = std::get<3>(tg);
            const bool accum = st->accum_norm_enabled && sm.defined() && sa.defined() && bm.defined() && ba.defined() &&
                               sm.device() == buf.device();
            if (accum) {
              const bool slot = b_idx < (size_t)(kSlots - 1);
              launch_finish(part, plan->tab, plan->n_ctas, bm.data_ptr<float>() + b_idx, ba.data_ptr<float>() + b_idx,
                            slot ? sm.data_ptr<float>() + (int64_t)b_idx * kStride : nullptr,
                            slot ? sa.data_ptr<float>() + (int64_t)b_idx * kStride : nullptr, s);
              st->dirty_gpu_accum.store(true, std::memory_order_release);
              st->buckets_accumulated.fetch_add(1, std::memory_order_relaxed);
              st->accum_numel.fetch_add(n, std::memory_order_release);
              int64_t cur = st->max_bucket_idx.load(std::memory_order_relaxed);
              while ((int64_t)b_idx > cur && !st->max_bucket_idx.compare_exchange_weak(cur, (int64_t)b_idx)) {}
            } else {
              st->fallback_required.store(true, std::memory_order_release);
            }
          } else {
            out.copy_(val);
            st->fallback_required.store(true, std::memory_order_release);
          }
          std::vector<WeakStorage> storages;
          storages.emplace_back(out.storage().getWeakStorageImpl());
          return std::make_tuple(c10::IValue(out), std::move(storages));
        },
        c10::TensorType::get());
  }
};

void register_hook(std::shared_ptr<c10d::Reducer> reducer, std::shared_ptr<G18State> st) {
  TORCH_CHECK(reducer != nullptr && st != nullptr && st->pg != nullptr, "reducer / state / pg must not be null");
  reducer->register_comm_hook(std::make_unique<G18DecoupledHook>(std::move(st)));
}

// ---- test helpers: the exact table builder / kernels on the current stream ----
at::Tensor t_make_table(int64_t n, std::vector<int64_t> offs, std::vector<int64_t> lens, std::vector<int64_t> cls) {
  TORCH_CHECK(offs.size() == lens.size() && lens.size() == cls.size(), "offs / lens / cls length mismatch");
  std::vector<Span> spans;
  for (size_t i = 0; i < offs.size(); ++i) spans.emplace_back(offs[i], lens[i], (int)cls[i]);
  std::string why;
  std::vector<int64_t> tab = make_table(n, spans, &why);
  TORCH_CHECK(!tab.empty(), "invalid spans: ", why);
  return torch::from_blob(tab.data(), {(int64_t)tab.size() / 4, 4}, torch::kInt64).clone();
}
void t_pack(const at::Tensor& buf, at::Tensor out, double inv_ws) {
  TORCH_CHECK(buf.is_cuda() && buf.scalar_type() == at::kFloat && buf.is_contiguous(), "t_pack: buf must be contiguous CUDA float32");
  TORCH_CHECK(out.is_cuda() && out.device() == buf.device() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() >= buf.numel(),
              "t_pack: out must be contiguous CUDA bf16 on buf.device with numel >= buf.numel");
  c10::cuda::CUDAGuard g(buf.device().index());
  launch_pack(buf, out, (float)inv_ws, at::cuda::getCurrentCUDAStream(buf.device().index()).stream());
}
void t_unpack_seg_finish(const at::Tensor& val, at::Tensor buf, const at::Tensor& tab, at::Tensor part, double clip,
                         at::Tensor bsq_m, at::Tensor bsq_a, int64_t b_idx, std::optional<at::Tensor> slot_m,
                         std::optional<at::Tensor> slot_a) {
  TORCH_CHECK(buf.is_cuda() && buf.scalar_type() == at::kFloat && buf.is_contiguous() && buf.numel() > 0, "bad buf");
  TORCH_CHECK(val.is_cuda() && val.device() == buf.device() && val.scalar_type() == at::kBFloat16 && val.is_contiguous() && val.numel() == buf.numel(), "bad val");
  TORCH_CHECK(bsq_m.is_cuda() && bsq_m.device() == buf.device() && bsq_m.scalar_type() == at::kFloat && bsq_m.is_contiguous(), "bad bsq_m");
  TORCH_CHECK(bsq_a.is_cuda() && bsq_a.device() == buf.device() && bsq_a.scalar_type() == at::kFloat && bsq_a.is_contiguous(), "bad bsq_a");
  TORCH_CHECK(b_idx >= 0 && b_idx < bsq_m.numel() && b_idx < bsq_a.numel(), "b_idx out of bounds");
  float* sm = nullptr;
  float* sa = nullptr;
  if (slot_m.has_value() && slot_m->defined()) {
    TORCH_CHECK(slot_m->is_cuda() && slot_m->device() == buf.device() && slot_m->scalar_type() == at::kFloat && slot_m->is_contiguous() && slot_m->numel() >= 1, "bad slot_m");
    sm = slot_m->data_ptr<float>();
  }
  if (slot_a.has_value() && slot_a->defined()) {
    TORCH_CHECK(slot_a->is_cuda() && slot_a->device() == buf.device() && slot_a->scalar_type() == at::kFloat && slot_a->is_contiguous() && slot_a->numel() >= 1, "bad slot_a");
    sa = slot_a->data_ptr<float>();
  }
  c10::cuda::CUDAGuard g(buf.device().index());
  TORCH_CHECK(tab.is_cuda() && tab.device() == buf.device() && tab.scalar_type() == at::kLong && tab.is_contiguous() && tab.numel() > 0 && tab.numel() % 4 == 0, "bad tab");
  TORCH_CHECK(part.is_cuda() && part.device() == buf.device() && part.scalar_type() == at::kDouble && part.is_contiguous() && part.numel() >= tab.numel() / 4, "bad part");
  {
    const at::Tensor tc = tab.cpu();
    const int64_t* t = tc.data_ptr<int64_t>();
    const int64_t ch = chunk_len(buf.numel());
    const int64_t n_rows = tc.numel() / 4;
    int64_t cursor = 0;
    for (int64_t r = 0; r < n_rows; ++r) {
      const int64_t lo = t[4 * r];
      const int64_t hi = t[4 * r + 1];
      const int64_t cls = t[4 * r + 2];
      TORCH_CHECK(lo == cursor && lo < hi && hi <= buf.numel() && hi - lo <= ch && cls >= 0 && cls <= 2,
                  "table row ", r, " must form a contiguous non-overlapping partition of [0, buf.numel())");
      cursor = hi;
    }
    TORCH_CHECK(cursor == buf.numel(), "table rows must cover [0, buf.numel()) exactly");
  }
  const int n_ctas = (int)(tab.numel() / 4);
  cudaStream_t s = at::cuda::getCurrentCUDAStream(buf.device().index()).stream();
  launch_seg(val, buf, tab, part, n_ctas, (float)clip, s);
  launch_finish(part, tab, n_ctas, bsq_m.data_ptr<float>() + b_idx, bsq_a.data_ptr<float>() + b_idx, sm, sa, s);
}
int64_t t_chunk_len(int64_t n) { return chunk_len(n); }

}  // namespace g18

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace g18;
  m.attr("MAX_BUCKETS") = kMaxBuckets;
  m.attr("SCALAR_MAX_NUMEL") = kScalarMaxNumel;
  py::class_<G18State, std::shared_ptr<G18State>>(m, "G18State", py::module_local())
      .def(py::init<c10::intrusive_ptr<c10d::ProcessGroup>, int64_t, int, double>(), py::arg("process_group"),
           py::arg("expected_trainable_numel") = 0, py::arg("world_size") = 0, py::arg("scalar_clip") = 1.0)
      .def("reset_step", &G18State::reset_step)
      .def("fold_overflow", &G18State::fold_overflow, py::arg("side"))
      .def("set_slots", &G18State::set_slots, py::arg("muon_bucket_sq_buf") = std::nullopt,
           py::arg("adamw_bucket_sq_buf") = std::nullopt)
      .def("set_muon_params", &G18State::set_muon_params, py::arg("params"))
      .def("set_scalar_clip", &G18State::set_scalar_clip, py::arg("scalar_clip"))
      .def("plan_info", &G18State::plan_info, py::arg("bucket_idx"))
      .def("plan_keys", &G18State::plan_keys)
      .def_property_readonly("scalar_clip", [](const G18State& s) { return (double)s.scalar_clip.load(); })
      .def_property_readonly("buckets_accumulated", [](const G18State& s) { return s.buckets_accumulated.load(); })
      .def_property_readonly("accum_numel", [](const G18State& s) { return s.accum_numel.load(); })
      .def_property_readonly("max_bucket_idx", [](const G18State& s) { return s.max_bucket_idx.load(); })
      .def_property_readonly("fallback_required", [](const G18State& s) { return s.fallback_required.load(); })
      .def_property_readonly("expected_trainable_numel", [](const G18State& s) { return s.expected_trainable_numel; })
      .def_property_readonly("world_size", [](const G18State& s) { return s.world_size; })
      .def_property_readonly("accum_norm_enabled", [](const G18State& s) { return s.accum_norm_enabled; })
      .def_property_readonly("plan_builds", [](const G18State& s) { return s.plan_builds.load(); })
      .def_property_readonly("plan_failures", [](const G18State& s) { return s.plan_failures.load(); })
      .def_property("_dirty_gpu_accum", [](const G18State& s) { return s.dirty_gpu_accum.load(); },
                    [](G18State& s, bool v) { s.dirty_gpu_accum.store(v); })
      .def_property_readonly("bsq_m", [](const G18State& s) { return s.bsq[0]; })
      .def_property_readonly("bsq_a", [](const G18State& s) { return s.bsq[1]; });
  m.def("register_hook", &register_hook, py::arg("reducer"), py::arg("state"));
  m.def("t_make_table", &t_make_table);
  m.def("t_pack", &t_pack);
  m.def("t_unpack_seg_finish", &t_unpack_seg_finish, py::arg("val"), py::arg("buf"), py::arg("tab"), py::arg("part"),
        py::arg("clip"), py::arg("bsq_m"), py::arg("bsq_a"), py::arg("b_idx"), py::arg("slot_m") = std::nullopt,
        py::arg("slot_a") = std::nullopt);
  m.def("t_chunk_len", &t_chunk_len);
}
"""

_EXT_BY_ARCH: dict[str, Any] = {}
_EXT_LOCK = threading.Lock()


def _g18_arch_spec() -> tuple[str, str]:
    """Return `(TORCH_CUDA_ARCH_LIST value, cache tag)` for the active CUDA device."""
    if torch.cuda.is_available():
        maj, min_ = torch.cuda.get_device_capability()
        suffix = "a" if (maj >= 9 and (maj > 9 or min_ >= 0)) else ""
        arch_str = f"{maj}.{min_}{suffix}"
        tag = f"sm{maj}{min_}{suffix}"
        return arch_str, tag
    return "10.3a", "sm103a"


def g18_src_hash() -> str:
    return hashlib.sha256((G18_KERNELS_SRC + G18_HOST_SRC).encode()).hexdigest()[:16]


def load_g18_ext() -> Any:
    """Rank-safe (file-locked) `load_inline` build under `.cache/torch_ext_g18/<tag>_<srchash>`."""
    arch_str, arch_tag = _g18_arch_spec()
    with _EXT_LOCK:
        cached = _EXT_BY_ARCH.get(arch_tag)
        if cached is not None:
            return cached
        import fcntl

        from torch.utils.cpp_extension import load_inline

        h = g18_src_hash()
        mod_name = f"g18_dec_zclip_{arch_tag}_{h}"
        bdir = G18_EXT_DIR / mod_name
        bdir.mkdir(parents=True, exist_ok=True)
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch_str
        try:
            with open(bdir / ".build.lock", "w") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    ext = load_inline(
                        name=mod_name, cpp_sources=[""], cuda_sources=[G18_KERNELS_SRC + G18_HOST_SRC],
                        build_directory=str(bdir), extra_cflags=["-O3", "-std=c++20"],
                        extra_cuda_cflags=["-O3", "-std=c++20"],     # never fast-math: IEEE NaN/Inf stay exact
                        with_cuda=True, verbose=False,
                    )
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        finally:
            if prev_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch
        _EXT_BY_ARCH[arch_tag] = ext
        return ext


# =============================================================================
# Parameter classification + optimizer-tree binding
# =============================================================================

_CHILD_ATTRS = ("matrix_opt", "aux_opt", "attn_opt", "mlp_opt", "aux_conv_opt", "pre_aux_conv_opt", "post_aux_conv_opt",
                "expert_opt", "base_opt", "aux_adam_opt", "adam_opt", "inner", "optimizer", "_optimizer")


def _iter_opt_nodes(optimizer: Any) -> list[tuple[str, Any, list[tuple[str, Any]]]]:
    """Deterministic DFS yielding `(path, node, children)` over the full optimizer tree."""
    nodes: list[tuple[str, Any, list[tuple[str, Any]]]] = []
    seen: set[int] = set()

    def walk(o: Any, path: str) -> None:
        if o is None or id(o) in seen:
            return
        seen.add(id(o))
        kids = [(a, getattr(o, a, None)) for a in _CHILD_ATTRS]
        kids = [(a, k) for a, k in kids if k is not None and k is not o]
        subs = getattr(o, "sub_optimizers", None)
        if not isinstance(subs, (list, tuple)):
            subs = getattr(o, "optimizers", None)
        if isinstance(subs, (list, tuple)):
            kids += [(f"sub{i}", s) for i, s in enumerate(subs) if s is not None and s is not o]
        nodes.append((path, o, kids))
        for a, k in kids:
            walk(k, f"{path}.{a}")

    walk(optimizer, "opt")
    return nodes


def optimizer_leaves(optimizer: Any) -> list[tuple[str, Any]]:
    """(path, leaf) for every stateful `torch.optim.Optimizer` node (incl. parents with child optimizers like
    `aux_opt` + `post_aux_conv_opt`) and any terminal leaf optimizer."""
    leaves: list[tuple[str, Any]] = []
    for path, node, kids in _iter_opt_nodes(optimizer):
        if isinstance(node, torch.optim.Optimizer) or not kids:
            leaves.append((path, node))
    return leaves


def is_muon_leaf(leaf: Any) -> bool:
    from second_opt.optimizers.muon import MuonOptimizer
    from second_opt.optimizers.okls import OKLSOptimizer
    return isinstance(leaf, (MuonOptimizer, OKLSOptimizer))


def _node_has_muon_descendant(node: Any) -> bool:
    return any(is_muon_leaf(sub) for _p, sub, _k in _iter_opt_nodes(node))


def classify_params(optimizer: Any, params: Iterable[torch.nn.Parameter],
                    *, sync_distributed: bool = True
                    ) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """(bucket0 Muon/OKLS numel>16, bucket1 other numel>16, bucket2 numel<=16) in `params` order.

    ZeRO-1 sharding safe: unions local Muon/OKLS leaf `param_groups` with global `ShardingPlan.all_specs`
    (`sharding`, `_sharding`, `aux_conv_sharding`, `_aux_conv_sharding`) AND (when distributed is initialized)
    takes the exact cross-rank union via `all_reduce(MAX)` so all ranks produce bit-identical bucket maps."""
    muon_ids: set[int] = set()
    for _path, leaf in optimizer_leaves(optimizer):
        if is_muon_leaf(leaf):
            for g in getattr(leaf, "param_groups", ()):
                for p in g.get("params", ()):
                    muon_ids.add(id(p))

    # Inspect global ZeRO-1 sharding plans across the optimizer tree so unowned Muon/OKLS params stay in Bucket 0
    # even before or without a collective (e.g. single-process multi-rank CPU repros).
    for _path, node, _kids in _iter_opt_nodes(optimizer):
        # Matrix sharding plan (HybridOptimizer.sharding / CompositeMatrixOptimizer.sharding)
        mat_node = getattr(node, "matrix_opt", None)
        mat_is_muon = (
            is_muon_leaf(node)
            or bool(getattr(node, "_matrix_is_muon", False))
            or (mat_node is not None and _node_has_muon_descendant(mat_node))
        )
        if mat_is_muon:
            for attr in ("sharding", "_sharding", "_matrix_sharding"):
                plan = getattr(node, attr, None)
                specs = getattr(plan, "all_specs", None)
                if specs is not None:
                    for s in specs:
                        sp = getattr(s, "param", None)
                        if sp is not None:
                            muon_ids.add(id(sp))
        # Aux-conv sharding plan (CompositeAuxOptimizer / UnifiedAuxConvNorMuon)
        for attr in ("aux_conv_sharding", "_aux_conv_sharding"):
            plan = getattr(node, attr, None)
            specs = getattr(plan, "all_specs", None)
            if specs is not None and _node_has_muon_descendant(node):
                for s in specs:
                    sp = getattr(s, "param", None)
                    if sp is not None:
                        muon_ids.add(id(sp))

    plist = [p for p in params if p.requires_grad]
    is_m = [1 if (p.numel() > SCALAR_MAX_NUMEL and id(p) in muon_ids) else 0 for p in plist]
    if sync_distributed and plist and torch.distributed.is_available() and torch.distributed.is_initialized():
        if torch.distributed.get_world_size() > 1:
            backend = str(torch.distributed.get_backend()).lower()
            sync_dev = plist[0].device if ("nccl" in backend and plist[0].is_cuda) else torch.device("cpu")
            flags = torch.tensor(is_m, dtype=torch.int32, device=sync_dev)
            torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
            is_m = flags.cpu().tolist()

    b0, b1, b2 = [], [], []
    for p, mf in zip(plist, is_m):
        if p.numel() <= SCALAR_MAX_NUMEL:
            b2.append(p)
        elif mf:
            b0.append(p)
        else:
            b1.append(p)
    return b0, b1, b2


@torch.no_grad()
def det_total_sq(params: Sequence[torch.nn.Parameter], device: torch.device) -> torch.Tensor | None:
    """FP64 ||g||^2 = sum of the squared per-tensor `torch._foreach_norm`s (no atomics); None without any grad."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return None
    norms = torch._foreach_norm([g if g.dtype == torch.float32 else g.float() for g in grads])
    return torch.stack([n.to(device=device, dtype=torch.float64) for n in norms]).square().sum()


@torch.no_grad()
def det_finalize(zc: Any, tot: torch.Tensor | None) -> None:
    """The stock ZClip finalize on a given FP64 ||g||^2 (`_zclip_finalize_only_kernel`, or `_finalize_pytorch` without
    Triton / CUDA); `tot=None` (no grads) leaves the EMA untouched with scale 1, like `compute_clip_scale`."""
    ec = importlib.import_module("second_opt.vos.ema_clip")
    if tot is None:
        zc._total_norm_buf.zero_()
        zc._clip_scale_buf.fill_(1.0)
        return
    if zc.use_triton and bool(getattr(ec, "_HAS_TRITON", False)) and zc.device.type == "cuda":
        zc._total_sq_buf.copy_(tot)
        zc._step += 1
        ec._zclip_finalize_only_kernel[(1,)](
            zc._total_sq_buf, zc._extra_sq_buf, zc._step_buf, zc._mu, zc._var, zc._total_norm_buf, zc._clip_scale_buf,
            zc.zmax, zc.alpha, zc.max_norm, zc.min_norm, zc.warmup_steps,
            HAS_EXTRA=False, RESET_TOTAL_SQ=True, GUARD_NONFINITE=zc.guard_nonfinite)
    else:
        zc._finalize_pytorch(tot.float().sqrt())


@torch.no_grad()
def det_compute_clip_scale(zc: Any, params: Sequence[torch.nn.Parameter], extra_sq: torch.Tensor | None = None) -> None:
    """Deterministic stand-in for `ema_clip.FusedGPUZClip.compute_clip_scale(params)` (whose full-grid norm kernel
    accumulates with `tl.atomic_add`): `det_total_sq(params) + extra_sq`, then `det_finalize`. Identical on every rank
    for identical grads."""
    tot = det_total_sq(params, zc.device)
    if extra_sq is not None:
        tot = (tot if tot is not None else torch.zeros((), device=zc.device, dtype=torch.float64)) \
            + extra_sq.to(device=zc.device, dtype=torch.float64)
    det_finalize(zc, tot)


class _SideView:
    """Per-side facade of a decoupled G14 hook state for `ema_clip.FusedGPUZClip.finalize_from_hook_accum`."""

    __slots__ = ("_st", "_side")

    def __init__(self, st: Any, side: int) -> None:
        self._st, self._side = st, side

    @property
    def fallback_required(self) -> bool:
        return bool(self._st.fallback_required)

    @property
    def buckets_accumulated(self) -> int:
        return int(self._st.buckets_accumulated)

    @property
    def accum_numel(self) -> int:
        return int(self._st.accum_numel)

    @property
    def expected_trainable_numel(self) -> int:
        return int(self._st.expected_trainable_numel)

    @property
    def uses_bucket_sq_buf(self) -> bool:
        self._st._cpp_state.fold_overflow(self._side)
        return True

    @property
    def _dirty_gpu_accum(self) -> bool:
        return bool(self._st._dirty_gpu_accum)

    @_dirty_gpu_accum.setter
    def _dirty_gpu_accum(self, value: bool) -> None:
        self._st._dirty_gpu_accum = bool(value)


class G18DecoupledZClip:
    """Two production `ema_clip.FusedGPUZClip`s (bucket 0 `muon`, bucket 1 `adamw`) + the bucket-2 scalar clamp.

    `clip(params, hook_state=st)` with a `decoupled_buckets=True` G14 hook state finalises both ZClips from the hook's
    private per-bucket slots (1 CTA each, 0 grad reads). Without a usable hook (no DDP / fallback) it clamps the
    scalars with torch ops (idempotent with the in-hook clamp) and computes each norm over its own param subset
    (deterministic FP64 `_foreach_norm` sums).

    Scope: opt-in decoupled ZClip (`--decoupled-zclip` in `train_vos.py`). It deliberately has no single `clip_scale`
    (bind with `attach(opt)`, never `attach_clip_scale_to_optimizer`, which would put one scale on every leaf); fork
    / rollback both buckets' EMA state via `fork_state()` / `load_fork_state()`. Like coupled `FusedGPUZClip`, it has
    no host-synced `last_step_skipped` attribute, so `getattr(zclip, "last_step_skipped", False)` behaves identically."""

    _FORK_ATTRS = ("_step", "_step_buf", "_mu", "_var")

    is_g18_decoupled = True

    def __init__(self, device: torch.device | str, *, muon_params: Sequence[torch.nn.Parameter],
                 adamw_params: Sequence[torch.nn.Parameter], scalar_params: Sequence[torch.nn.Parameter],
                 scalar_clip: float = DEFAULT_SCALAR_CLIP, zclip_kwargs: dict[str, Any] | None = None,
                 muon_kwargs: dict[str, Any] | None = None, adamw_kwargs: dict[str, Any] | None = None,
                 allow_plan_fallback: bool = False) -> None:
        ec = importlib.import_module("second_opt.vos.ema_clip")
        base = dict(zmax=2.5, alpha=0.97, max_norm=1.0, min_norm=0.5, warmup_steps=20, guard_nonfinite=True)
        base.update(zclip_kwargs or {})
        self.muon = ec.FusedGPUZClip(device, apply_scale=False, **{**base, **(muon_kwargs or {})})
        self.adamw = ec.FusedGPUZClip(device, apply_scale=False, **{**base, **(adamw_kwargs or {})})
        self.device = self.muon.device
        if not (math.isfinite(float(scalar_clip)) and float(scalar_clip) > 0.0):
            raise ValueError(f"scalar_clip must be finite and > 0, got {scalar_clip}")
        self.scalar_clip = float(scalar_clip)
        self.muon_params = list(muon_params)
        self.adamw_params = list(adamw_params)
        self.scalar_params = list(scalar_params)
        ids = [id(p) for p in self.muon_params + self.adamw_params + self.scalar_params]
        if len(ids) != len(set(ids)):
            raise ValueError("a parameter appears in more than one bucket")
        bad = [tuple(p.shape) for p in self.muon_params + self.adamw_params if p.numel() <= SCALAR_MAX_NUMEL]
        bad += [tuple(p.shape) for p in self.scalar_params if p.numel() > SCALAR_MAX_NUMEL]
        if bad:
            raise ValueError(f"bucket / numel mismatch (scalar bucket is numel <= {SCALAR_MAX_NUMEL}): {bad[:4]}")
        self._ec_has_triton = bool(getattr(ec, "_HAS_TRITON", False))
        self._total_norm_buf = torch.zeros((), device=self.device, dtype=torch.float32)
        self._qnan32_buf = torch.full((1,), float("nan"), device=self.device, dtype=torch.float32)
        self.last_path = "none"
        self.allow_plan_fallback = bool(allow_plan_fallback)
        self._plan_failures_seen = 0

    # -- construction / binding ---------------------------------------------------------------------------------
    @classmethod
    def from_optimizer(cls, optimizer: Any, params: Iterable[torch.nn.Parameter], device: torch.device | str,
                       **kw: Any) -> "G18DecoupledZClip":
        b0, b1, b2 = classify_params(optimizer, params)
        return cls(device, muon_params=b0, adamw_params=b1, scalar_params=b2, **kw)

    def attach(self, optimizer: Any) -> dict[str, Any]:
        """Bind `muon.clip_scale` to every Muon-family / OKLS leaf and `adamw.clip_scale` to every other stateful leaf
        via native Pass-1 `set_fused_clip_scale`. Handles stateful parents that also carry child optimizers (e.g.
        `aux_opt` with `post_aux_conv_opt`). Raises on any unsupported leaf."""
        mids = {id(p) for p in self.muon_params}
        leaves = optimizer_leaves(optimizer)
        # Collect params owned by deeper child optimizers so a parent whose `param_groups` mirrors children
        # isn't falsely flagged for bucket disagreement (only its OWN params are validated against its bucket).
        nodes_by_id = {id(n): (p, k) for p, n, k in _iter_opt_nodes(optimizer)}

        def _child_param_ids(node: Any) -> set[int]:
            out: set[int] = set()
            stack = [c for _a, c in nodes_by_id.get(id(node), ("", []))[1]]
            visited: set[int] = set()
            while stack:
                cur = stack.pop()
                if id(cur) in visited:
                    continue
                visited.add(id(cur))
                if isinstance(cur, torch.optim.Optimizer):
                    for g in getattr(cur, "param_groups", ()):
                        for p in g.get("params", ()):
                            out.add(id(p))
                for _a, nxt in nodes_by_id.get(id(cur), ("", []))[1]:
                    stack.append(nxt)
            return out

        rep: dict[str, Any] = {}
        for path, leaf in leaves:
            muon = is_muon_leaf(leaf)
            c_ids = _child_param_ids(leaf)
            lp = [p for g in getattr(leaf, "param_groups", ()) for p in g.get("params", ())
                  if p.requires_grad and id(p) not in c_ids]
            wrong = [tuple(p.shape) for p in lp if (id(p) in mids) != (muon and p.numel() > SCALAR_MAX_NUMEL)]
            if wrong:
                raise RuntimeError(f"{path}: params disagree with the bucket classification: {wrong[:4]}")
            scale = self.muon.clip_scale if muon else self.adamw.clip_scale
            fn = getattr(leaf, "set_fused_clip_scale", None)
            if callable(fn):
                fn(scale)
            else:
                raise RuntimeError(f"{path}: {type(leaf).__name__} has no native set_fused_clip_scale support")
            rep[path] = {"type": type(leaf).__name__, "bucket": "muon" if muon else "adamw", "n_params": len(lp)}
        self.muon.apply_scale = self.adamw.apply_scale = False
        return rep

    @torch.no_grad()
    def reset_stats(self) -> None:
        """Reset online ZClip running EMA statistics on both sides (called across ProgRes / T=16 stage switches)."""
        self.muon.reset_stats()
        self.adamw.reset_stats()

    # -- fork / rollback ------------------------------------------------------------------------------------------
    def fork_state(self) -> dict[str, dict[str, Any]]:
        """Per-side ZClip EMA state (`_step`, `_step_buf`, `_mu`, `_var`) as CPU copies."""
        return {side: {a: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                       for a in self._FORK_ATTRS for v in (getattr(z, a),)}
                for side, z in (("muon", self.muon), ("adamw", self.adamw))}

    def load_fork_state(self, st: dict[str, dict[str, Any]]) -> None:
        """Atomically validate and restore per-side ZClip EMA state, rejecting NaN/Inf/negative stats (`Astra Pass-16 P1 #19`)."""
        if not isinstance(st, dict):
            raise ValueError(f"Malformed decoupled ZClip fork_state: expected dict, got {type(st).__name__}")
        validated: list[tuple[Any, str, Any]] = []
        for side, z in (("muon", self.muon), ("adamw", self.adamw)):
            s_dict = st.get(side)
            if not isinstance(s_dict, dict):
                raise ValueError(f"Malformed decoupled ZClip fork_state[{side!r}]: expected dict")
            step_int: int | None = None
            step_buf_int: int | None = None
            for a in self._FORK_ATTRS:
                if a not in s_dict:
                    raise ValueError(f"Missing decoupled ZClip fork_state[{side!r}][{a!r}]")
                v = s_dict[a]
                cur = getattr(z, a)
                if isinstance(cur, torch.Tensor):
                    if not isinstance(v, torch.Tensor) or tuple(v.shape) != tuple(cur.shape):
                        raise ValueError(
                            f"Invalid decoupled ZClip tensor {side}.{a}: expected shape {tuple(cur.shape)}, "
                            f"got {type(v).__name__} {tuple(v.shape) if isinstance(v, torch.Tensor) else None}"
                        )
                    if v.is_complex() or v.dtype == torch.bool:
                        raise ValueError(f"Invalid decoupled ZClip tensor {side}.{a}: unsupported dtype {v.dtype}")
                    if not cur.is_floating_point():
                        # Check source integrality & exact destination range BEFORE casting counters so
                        # int64 values like 2**32 NEVER wrap to int32 zero (`Astra Pass-18 P1 #10`)!
                        if v.is_floating_point():
                            raise ValueError(
                                f"Non-integer decoupled ZClip tensor {side}.{a} (dtype={v.dtype}) rejected on restore"
                            )
                        iinfo_d = torch.iinfo(cur.dtype)
                        for iv_d in v.detach().to(device="cpu").reshape(-1).tolist():
                            iv_di = int(iv_d)
                            if iv_di < iinfo_d.min or iv_di > iinfo_d.max:
                                raise ValueError(
                                    f"Out-of-range decoupled ZClip integer tensor {side}.{a}={iv_di} for {cur.dtype}"
                                )
                            if a in ("_var", "_step_buf") and iv_di < 0:
                                raise ValueError(
                                    f"Negative decoupled ZClip integer tensor {side}.{a}={iv_di} rejected on restore"
                                )
                    t_conv = v.detach().to(device=cur.device, dtype=cur.dtype)
                    if not bool(torch.isfinite(t_conv).all().item()):
                        raise ValueError(f"Non-finite decoupled ZClip tensor {side}.{a} rejected on restore")
                    # `_mu` is EMA of log(grad_norm) and is legitimately negative when grad_norm < 1.0 (`Astra Pass-17 P0 #1`).
                    # Validate AFTER converting to `cur.dtype` so FP64 overflow to FP32 Inf is rejected (`Astra Pass-17 P1 #2`).
                    if a in ("_var", "_step_buf") and bool((t_conv < 0).any().item()):
                        raise ValueError(f"Negative decoupled ZClip tensor {side}.{a} rejected on restore")
                    if a == "_step_buf":
                        step_buf_int = int(t_conv.item())
                    validated.append((z, a, t_conv))
                else:
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        raise ValueError(f"Invalid decoupled ZClip scalar {side}.{a}={v!r}")
                    if isinstance(cur, int):
                        if not isinstance(v, int) or int(v) < 0:
                            raise ValueError(f"Invalid decoupled ZClip int {side}.{a}={v!r}")
                        step_int = int(v)
                        validated.append((z, a, int(v)))
                    else:
                        fv = float(v)
                        if not math.isfinite(fv) or (a in ("_var",) and fv < 0.0):
                            raise ValueError(f"Invalid decoupled ZClip float {side}.{a}={v!r}")
                        validated.append((z, a, fv))
            # Guarded non-finite steps advance `_step` while leaving `_step_buf` unchanged (`0 <= _step_buf <= _step`, `Astra Pass-17 P1 #1`).
            if step_int is not None and step_buf_int is not None and step_buf_int > step_int:
                raise ValueError(f"Inconsistent decoupled ZClip {side} _step_buf={step_buf_int} > _step={step_int}")
        with torch.no_grad():
            for z, a, val_v in validated:
                if isinstance(val_v, torch.Tensor):
                    getattr(z, a).copy_(val_v)
                else:
                    setattr(z, a, val_v)

    # -- step -----------------------------------------------------------------------------------------------------
    @property
    def clip_scales(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.muon.clip_scale, self.adamw.clip_scale

    @property
    def last_total_norm(self) -> torch.Tensor:
        return self._total_norm_buf

    @torch.no_grad()
    def clamp_scalars_(self) -> torch.Tensor | None:
        """Torch-op scalar clamp (bit-identical semantics to the kernel: finite -> clamp, non-finite kept); returns the
        FP64 non-finite poison sum (exactly 0.0 while every scalar gradient is finite), or None without scalar grads."""
        gs = [p.grad for p in self.scalar_params if p.grad is not None]
        if not gs:
            return None
        c = self.scalar_clip
        pois = torch.zeros((), device=gs[0].device, dtype=torch.float64)
        for g in gs:
            fin = torch.isfinite(g)
            pz = torch.where(fin, torch.zeros_like(g), g).double()
            c_eff = min(c, float(torch.finfo(g.dtype).max)) if g.is_floating_point() else c
            g.copy_(torch.where(fin, g.clamp(-c_eff, c_eff), g))
            pois = pois + (pz * pz).sum()
        return pois

    @torch.no_grad()
    def clip(self, parameters: Iterable[torch.nn.Parameter] | None = None, *, hook_state: Any = None,
             allow_hook: bool = True, out_norm: torch.Tensor | None = None) -> torch.Tensor:
        del parameters   # the buckets are fixed at construction
        hs = hook_state
        if hs is not None and not getattr(hs, "decoupled_buckets", False):
            raise TypeError("G18DecoupledZClip needs a decoupled_buckets=True G14 hook state (or hook_state=None)")
        if hs is not None:
            pf = int(getattr(hs._cpp_state, "plan_failures", 0))
            if pf > self._plan_failures_seen:
                self._plan_failures_seen = pf
                if not self.allow_plan_fallback:
                    cs = hs._cpp_state
                    bad = {int(k): cs.plan_info(k) for k in cs.plan_keys() if not cs.plan_info(k).get("ok", True)} \
                        if hasattr(cs, "plan_keys") else {}
                    raise RuntimeError(f"G18 decoupled hook: {pf} DDP bucket chunk table(s) failed validation "
                                       f"({ {k: v.get('why') for k, v in bad.items()} }); those buckets were unpacked "
                                       "without the decoupled norms / scalar clamp. Pass allow_plan_fallback=True to "
                                       "accept the (deterministic) subset-norm fallback instead.")
        capable = (self._ec_has_triton and self.device.type == "cuda" and self.muon.use_triton and self.adamw.use_triton)
        use_hook = bool(allow_hook and capable and hs is not None and not hs.fallback_required
                        and hs.buckets_accumulated > 0 and hs.accum_numel == hs.expected_trainable_numel)
        if use_hook:
            # Fold overflow buckets (>=63) on BOTH sides first, then cross-poison slot 63 (col 0) on-device
            # (0 D2H syncs) so FP32 overflow during overflow folding or 64-slot summation invalidates BOTH sides!
            hs._cpp_state.fold_overflow(0)
            hs._cpp_state.fold_overflow(1)
            m_col0 = self.muon._bucket_sq_buf[:, 0]
            a_col0 = self.adamw._bucket_sq_buf[:, 0]
            bad_fold = ~(torch.isfinite(m_col0.sum()) & torch.isfinite(a_col0.sum()))
            qnan32 = self._qnan32_buf.to(dtype=m_col0.dtype)
            m_col0[63:64].copy_(torch.where(bad_fold, qnan32, m_col0[63:64]))
            a_col0[63:64].copy_(torch.where(bad_fold, qnan32, a_col0[63:64]))

            class _PreFoldedSideView:
                __slots__ = ("_hs",)

                def __init__(self, inner: Any) -> None:
                    self._hs = inner

                @property
                def fallback_required(self) -> bool:
                    return bool(self._hs.fallback_required)

                @property
                def buckets_accumulated(self) -> int:
                    return int(self._hs.buckets_accumulated)

                @property
                def accum_numel(self) -> int:
                    return int(self._hs.accum_numel)

                @property
                def expected_trainable_numel(self) -> int:
                    return int(self._hs.expected_trainable_numel)

                @property
                def uses_bucket_sq_buf(self) -> bool:
                    return True

                @property
                def _dirty_gpu_accum(self) -> bool:
                    return bool(self._hs._dirty_gpu_accum)

                @_dirty_gpu_accum.setter
                def _dirty_gpu_accum(self, value: bool) -> None:
                    self._hs._dirty_gpu_accum = bool(value)

            pf_view = _PreFoldedSideView(hs)
            has_m = len(self.muon_params) > 0
            has_a = len(self.adamw_params) > 0
            if has_m:
                self.muon.finalize_from_hook_accum(self.muon_params, pf_view)
            else:
                self.muon._bucket_sq_buf.zero_()
            if has_a:
                self.adamw.finalize_from_hook_accum(self.adamw_params, pf_view)
            else:
                self.adamw._bucket_sq_buf.zero_()
            if (not has_m) or (not has_a):
                ones_f = torch.ones((), device=self.device, dtype=torch.float32)
                zeros_f = torch.zeros((), device=self.device, dtype=torch.float32)
                qnan_f = torch.full((), float("nan"), device=self.device, dtype=torch.float32)
                if not has_m:
                    bad_other = bad_fold | (
                        ~torch.isfinite(self.adamw._total_norm_buf) if has_a else torch.zeros_like(bad_fold)
                    )
                    self.muon._clip_scale_buf.copy_(torch.where(bad_other, zeros_f, ones_f))
                    self.muon._total_norm_buf.copy_(torch.where(bad_other, qnan_f, zeros_f))
                if not has_a:
                    bad_other = bad_fold | (
                        ~torch.isfinite(self.muon._total_norm_buf) if has_m else torch.zeros_like(bad_fold)
                    )
                    self.adamw._clip_scale_buf.copy_(torch.where(bad_other, zeros_f, ones_f))
                    self.adamw._total_norm_buf.copy_(torch.where(bad_other, qnan_f, zeros_f))
                if (not has_m) and (not has_a):
                    hs._dirty_gpu_accum = False
            self.last_path = "hook"
        else:
            # fallback (no DDP / non-fast bucket / allow_hook=False): drop any partial hook accumulation exactly like
            # `finalize_from_hook_accum` does, then the deterministic subset norms (+ the scalar poison)
            if hs is not None and (hs._dirty_gpu_accum or hs.buckets_accumulated > 0):
                self.muon._bucket_sq_buf.zero_()
                self.adamw._bucket_sq_buf.zero_()
                hs._dirty_gpu_accum = False
            poison = self.clamp_scalars_()
            t0 = det_total_sq(self.muon_params, self.device)
            t1 = det_total_sq(self.adamw_params, self.device)
            has0 = t0 is not None
            has1 = t1 is not None
            z = torch.zeros((), device=self.device, dtype=torch.float64)
            p_bad = (
                ~torch.isfinite(poison.to(self.device))
                if poison is not None
                else torch.zeros((), device=self.device, dtype=torch.bool)
            )
            if poison is not None:
                p_dev = poison.to(self.device)
                if has0:
                    t0 = t0 + p_dev
                if has1:
                    t1 = t1 + p_dev
            if has0 or has1 or (poison is not None):      # whole-step parity without stepping empty buckets on finite scalars
                t0_f = (t0 if has0 else z).float()
                t1_f = (t1 if has1 else z).float()
                bad = p_bad | (~(torch.isfinite(t0_f) & torch.isfinite(t1_f)))
                qnan = torch.full((), float("nan"), device=self.device, dtype=torch.float64)
                det_finalize(self.muon, torch.where(bad, qnan, t0) if has0 else None)
                det_finalize(self.adamw, torch.where(bad, qnan, t1) if has1 else None)
                if not has0:
                    self.muon._clip_scale_buf.copy_(
                        torch.where(bad, torch.zeros_like(self.muon._clip_scale_buf), self.muon._clip_scale_buf)
                    )
                    self.muon._total_norm_buf.copy_(
                        torch.where(bad, qnan.float(), self.muon._total_norm_buf)
                    )
                if not has1:
                    self.adamw._clip_scale_buf.copy_(
                        torch.where(bad, torch.zeros_like(self.adamw._clip_scale_buf), self.adamw._clip_scale_buf)
                    )
                    self.adamw._total_norm_buf.copy_(
                        torch.where(bad, qnan.float(), self.adamw._total_norm_buf)
                    )
            else:
                det_finalize(self.muon, None)
                det_finalize(self.adamw, None)
            self.last_path = "fallback"
        torch.hypot(self.muon.last_total_norm, self.adamw.last_total_norm, out=self._total_norm_buf)
        if out_norm is not None:
            out_norm.copy_(self._total_norm_buf.reshape(out_norm.shape))
            return out_norm
        return self._total_norm_buf


# =============================================================================
# Hooks used by G14's opt-in `decoupled_buckets=True` branch
# =============================================================================


def new_cpp_state(process_group: Any, *, expected_trainable_numel: int, world_size: int = 0, zclip: Any = None) -> Any:
    ext = load_g18_ext()
    st = ext.G18State(process_group=process_group, expected_trainable_numel=int(expected_trainable_numel),
                      world_size=int(world_size), scalar_clip=float(getattr(zclip, "scalar_clip", DEFAULT_SCALAR_CLIP)))
    bind_decoupled_zclip(st, zclip)
    return st


def bind_decoupled_zclip(cpp_state: Any, zclip: Any) -> None:
    """Point the C++ state at the two ZClips' slot buffers, the bucket-0 param set and the scalar clip."""
    if zclip is None:
        cpp_state.set_slots(None, None)
        return
    if not getattr(zclip, "is_g18_decoupled", False):
        raise TypeError(f"decoupled_buckets=True needs a G18DecoupledZClip, got {type(zclip).__name__}")
    on_cuda = zclip.device.type == "cuda"
    cpp_state.set_slots(zclip.muon._bucket_sq_buf if on_cuda else None, zclip.adamw._bucket_sq_buf if on_cuda else None)
    cpp_state.set_muon_params(list(zclip.muon_params))
    cpp_state.set_scalar_clip(float(zclip.scalar_clip))


def register_hook(ddp_model: Any, cpp_state: Any) -> None:
    load_g18_ext().register_hook(ddp_model.reducer, cpp_state)

__all__ = [
    "CLS_ADAMW",
    "CLS_MUON",
    "CLS_SCALAR",
    "DEFAULT_SCALAR_CLIP",
    "G18DecoupledZClip",
    "G18_HOST_SRC",
    "G18_KERNELS_SRC",
    "SCALAR_MAX_NUMEL",
    "bind_decoupled_zclip",
    "classify_params",
    "det_finalize",
    "det_total_sq",
    "g18_src_hash",
    "is_muon_leaf",
    "load_g18_ext",
    "new_cpp_state",
    "optimizer_leaves",
    "register_hook",
]
