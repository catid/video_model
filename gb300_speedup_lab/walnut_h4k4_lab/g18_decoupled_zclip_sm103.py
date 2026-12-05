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
            clamped; it poisons both norms, so guard_nonfinite skips the step exactly as the coupled ZClip would.
            Any non-finite bucket-0 / bucket-1 element likewise poisons BOTH norms (whole-step parity with the coupled
            ZClip: never a half step where one optimizer family moves and the other is skipped).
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
`load_g18_ext`, `new_cpp_state` / `bind_decoupled_zclip` (used by G14's opt-in branch), `make_hard_batch`, the
`diag` and `ddp2node` modes. Read-only imports only (`second_opt.*`, sibling lab modules); zero edits to
`b300_400m_scratch/`.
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

G18_EXT_DIR = Path(os.environ.get("G18_TORCH_EXT_DIR", "/home/catid/gb300_runs/alf_128m/cache/torch_ext_g18"))
SCALAR_MAX_NUMEL = 16
CLS_MUON, CLS_ADAMW, CLS_SCALAR = 0, 1, 2
# Default bucket-2 clamp. In the 60-step 400M H4-K4 diagnostic the largest natural |g| over all 24 numel <= 16 params was
# 1.2 (`decoder.s2_convex_up.mask_head_s2.bias`); every other scalar stayed <= 0.16. 2.0 never clamps a natural step,
# and it clamps a 1000x spike on any of the 7 scalars whose gradient can matter (spiked |g| 2.9 - 30).
DEFAULT_SCALAR_CLIP = 2.0
OUT_JSON = "/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g18a_zclip_hijack_decoupled_gb300_bench.json"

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
// skips the step on both ZClips (guard_nonfinite), exactly like one global norm would.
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
      compressed = buf.to(at::kBFloat16);
      compressed.div_((double)ws);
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
  c10::cuda::CUDAGuard g(buf.device().index());
  launch_pack(buf, out, (float)inv_ws, at::cuda::getCurrentCUDAStream(buf.device().index()).stream());
}
void t_unpack_seg_finish(const at::Tensor& val, at::Tensor buf, const at::Tensor& tab, at::Tensor part, double clip,
                         at::Tensor bsq_m, at::Tensor bsq_a, int64_t b_idx, std::optional<at::Tensor> slot_m,
                         std::optional<at::Tensor> slot_a) {
  c10::cuda::CUDAGuard g(buf.device().index());
  TORCH_CHECK(tab.is_cuda() && tab.scalar_type() == at::kLong && tab.is_contiguous() && tab.numel() % 4 == 0, "bad tab");
  TORCH_CHECK(part.scalar_type() == at::kDouble && part.numel() >= tab.numel() / 4, "bad part");
  {
    const at::Tensor tc = tab.cpu();
    const int64_t* t = tc.data_ptr<int64_t>();
    const int64_t ch = chunk_len(buf.numel());
    for (int64_t r = 0; r < tc.numel() / 4; ++r)
      TORCH_CHECK(t[4 * r] >= 0 && t[4 * r] < t[4 * r + 1] && t[4 * r + 1] <= buf.numel() && t[4 * r + 1] - t[4 * r] <= ch,
                  "table row ", r, " is not a chunk of this buffer");
  }
  const int n_ctas = (int)(tab.numel() / 4);
  cudaStream_t s = at::cuda::getCurrentCUDAStream(buf.device().index()).stream();
  launch_seg(val, buf, tab, part, n_ctas, (float)clip, s);
  float* sm = (slot_m.has_value() && slot_m->defined()) ? slot_m->data_ptr<float>() : nullptr;
  float* sa = (slot_a.has_value() && slot_a->defined()) ? slot_a->data_ptr<float>() : nullptr;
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

_EXT: Any = None
_EXT_LOCK = threading.Lock()


def g18_src_hash() -> str:
    return hashlib.sha256((G18_KERNELS_SRC + G18_HOST_SRC).encode()).hexdigest()[:16]


def load_g18_ext() -> Any:
    """Rank-safe (file-locked) `load_inline` build under `/home/.../cache/torch_ext_g18/<srchash>` for sm_103a."""
    global _EXT
    with _EXT_LOCK:
        if _EXT is not None:
            return _EXT
        import fcntl

        from torch.utils.cpp_extension import load_inline

        h = g18_src_hash()
        bdir = G18_EXT_DIR / f"g18_dec_zclip_{h}"
        bdir.mkdir(parents=True, exist_ok=True)
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "10.3a"
        try:
            with open(bdir / ".build.lock", "w") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    _EXT = load_inline(
                        name=f"g18_dec_zclip_{h}", cpp_sources=[""], cuda_sources=[G18_KERNELS_SRC + G18_HOST_SRC],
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
        return _EXT


# =============================================================================
# Parameter classification + optimizer-tree binding
# =============================================================================

_CHILD_ATTRS = ("matrix_opt", "aux_opt", "attn_opt", "mlp_opt", "aux_conv_opt", "pre_aux_conv_opt", "post_aux_conv_opt",
                "expert_opt", "base_opt", "aux_adam_opt", "adam_opt")


def _group_params(o: Any) -> list[torch.nn.Parameter]:
    try:
        groups = getattr(o, "param_groups", None) or []
    except Exception:  # noqa: BLE001  (a container whose property raises has no own groups)
        return []
    return [p for g in groups if isinstance(g, dict) for p in g.get("params", []) if isinstance(p, torch.Tensor)]


def optimizer_leaves_with_params(optimizer: Any) -> list[tuple[str, Any, list[torch.nn.Parameter]]]:
    """`(path, optimizer, own_params)` for every optimizer that owns parameters, deduplicated by `id`:
      * every leaf (no child optimizers; same child attributes as `fused_zclip.attach_clip_scale_to_optimizer`),
        with all of its params;
      * every STATEFUL PARENT, i.e. an optimizer that holds child optimizers AND params of its own that no
        descendant owns, with just those own params. Pure containers (`HybridOptimizer`, `_CompositeAuxOptimizer`,
        the attn/mlp matrix pair), whose `param_groups` only re-export their children's groups, own nothing and
        are skipped.
    Children come before their parent; a param owned by several optimizers is reported for the first one only."""
    out: list[tuple[str, Any, list[torch.nn.Parameter]]] = []
    seen_opt: set[int] = set()
    claimed: set[int] = set()

    def walk(o: Any, path: str) -> set[int]:
        if o is None or id(o) in seen_opt:
            return set()
        seen_opt.add(id(o))
        kids = [(a, getattr(o, a, None)) for a in _CHILD_ATTRS]
        kids = [(a, k) for a, k in kids if k is not None and k is not o]
        kids += [(f"sub{i}", s) for i, s in enumerate(getattr(o, "sub_optimizers", []) or []) if s is not None and s is not o]
        covered: set[int] = set()
        for a, k in kids:
            covered |= walk(k, f"{path}.{a}")
        own: list[torch.nn.Parameter] = []
        for p in _group_params(o):
            if id(p) not in covered and id(p) not in claimed:
                own.append(p)
                claimed.add(id(p))
        if own or not kids:
            out.append((path, o, own))
        return covered | {id(p) for p in own}

    walk(optimizer, "opt")
    return out


def optimizer_leaves(optimizer: Any) -> list[tuple[str, Any]]:
    """`(path, optimizer)` for every leaf AND every stateful parent (see `optimizer_leaves_with_params`)."""
    return [(path, o) for path, o, _own in optimizer_leaves_with_params(optimizer)]


def is_muon_leaf(leaf: Any) -> bool:
    from second_opt.optimizers.muon import MuonOptimizer
    from second_opt.optimizers.okls import OKLSOptimizer
    return isinstance(leaf, (MuonOptimizer, OKLSOptimizer))


def _ddp_world(process_group: Any) -> int:
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        return 1
    return int(dist.get_world_size(process_group))


def _collective_device(process_group: Any) -> torch.device:
    import torch.distributed as dist
    backend = str(dist.get_backend(process_group)).lower()
    if "nccl" in backend and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def classify_params(optimizer: Any, params: Iterable[torch.nn.Parameter], *, process_group: Any = None,
                    sync_ranks: bool | None = None
                    ) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """(bucket0 Muon/OKLS numel>16, bucket1 other numel>16, bucket2 numel<=16) in `params` order.

    ZeRO-1 (G21-A2, Astra-6.2): a sharded `MuonOptimizer` / `OKLSOptimizer` leaf only holds the matrices its rank
    OWNS, so a purely local classification would put each rank's unowned matrices in bucket 1 and the buckets would
    differ across ranks. Under an initialised process group with world_size > 1 (or `sync_ranks=True`), the local
    0/1 Muon flags over the canonical ordered trainable `params` are combined with ONE `all_reduce(MAX)` at init, so
    every rank gets the exact global union in bucket 0. The ranks' param lists are verified identical first
    (count / numel / shape signature via `all_reduce` MAX vs MIN), and a mismatch raises on every rank. With
    world_size 1 (or `sync_ranks=False`) the result is the purely local classification, as before."""
    import torch.distributed as dist

    plist = [p for p in params if p.requires_grad]
    muon_ids = {id(p) for _path, leaf, own in optimizer_leaves_with_params(optimizer) if is_muon_leaf(leaf) for p in own}
    flags = [1 if (p.numel() > SCALAR_MAX_NUMEL and id(p) in muon_ids) else 0 for p in plist]
    ws = _ddp_world(process_group)
    do_sync = (ws > 1) if sync_ranks is None else bool(sync_ranks)
    if do_sync:
        if ws <= 1:
            raise RuntimeError("classify_params(sync_ranks=True) needs an initialised process group")
        dev = _collective_device(process_group)
        sig = [len(plist), sum(int(p.numel()) for p in plist),
               sum((i + 1) * int(p.numel()) for i, p in enumerate(plist)) % (2 ** 61 - 1),
               sum((i + 1) * (int(p.dim()) + 1) * (int(p.shape[0]) if p.dim() else 1) for i, p in enumerate(plist)) % (2 ** 61 - 1)]
        smax = torch.tensor(sig, dtype=torch.int64, device=dev)
        smin = smax.clone()
        dist.all_reduce(smax, op=dist.ReduceOp.MAX, group=process_group)
        dist.all_reduce(smin, op=dist.ReduceOp.MIN, group=process_group)
        if not torch.equal(smax, smin):
            raise RuntimeError(f"classify_params: the ranks' trainable param lists differ (signature max {smax.tolist()} "
                               f"!= min {smin.tolist()}); the decoupled buckets would diverge across ranks")
        f = torch.tensor(flags if flags else [0], dtype=torch.int32, device=dev)
        dist.all_reduce(f, op=dist.ReduceOp.MAX, group=process_group)
        flags = [int(x) for x in f.tolist()][: len(plist)]
    b0, b1, b2 = [], [], []
    for p, fl in zip(plist, flags):
        if p.numel() <= SCALAR_MAX_NUMEL:
            b2.append(p)
        elif fl:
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

    Scope: an opt-in lab API, NOT wired into train_vos `--zclip`. It deliberately has no single `clip_scale` (bind with
    `attach(opt)`, never `attach_clip_scale_to_optimizer`, which would put one scale on every leaf), and train_vos's
    `_ZCLIP_FORK_ATTRS` / `last_step_skipped` reads do not apply: fork / rollback the EMA state with
    `fork_state()` / `load_fork_state()`. The coupled `ema_clip.FusedGPUZClip` has no `last_step_skipped` either, so a
    trainer's `getattr(zclip, "last_step_skipped", False)` behaves the same for both."""

    _FORK_ATTRS = ("_step", "_step_buf", "_mu", "_var", "_total_norm_buf", "_clip_scale_buf")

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
        self.last_path = "none"
        self.allow_plan_fallback = bool(allow_plan_fallback)
        self._plan_failures_seen = 0

    # -- construction / binding ---------------------------------------------------------------------------------
    @classmethod
    def from_optimizer(cls, optimizer: Any, params: Iterable[torch.nn.Parameter], device: torch.device | str, *,
                       process_group: Any = None, sync_ranks: bool | None = None, **kw: Any) -> "G18DecoupledZClip":
        """Buckets from `classify_params` (cross-rank Muon union under DDP / ZeRO-1, see there)."""
        b0, b1, b2 = classify_params(optimizer, params, process_group=process_group, sync_ranks=sync_ranks)
        return cls(device, muon_params=b0, adamw_params=b1, scalar_params=b2, **kw)

    def attach(self, optimizer: Any) -> dict[str, Any]:
        """Bind `muon.clip_scale` to every Muon-family / OKLS leaf and `adamw.clip_scale` to every other leaf (native
        Pass-1 `set_fused_clip_scale`, else the lab `fused_zclip` attach helpers). Raises on an unsupported leaf."""
        from gb300_speedup_lab.opt_ema import fused_zclip as fz
        from second_opt.optimizers.common import CautiousAdamW
        from second_opt.optimizers.muon import MuonOptimizer
        from second_opt.optimizers.okls import OKLSOptimizer

        mids = {id(p) for p in self.muon_params}
        rep: dict[str, Any] = {}
        # parents BEFORE their children: upstream composite `set_fused_clip_scale` recurses into its children, so a
        # stateful parent bound last could overwrite a Muon child's scale with the AdamW one; children bound after it
        # always end up with their own bucket's scale
        for path, leaf, own in reversed(list(optimizer_leaves_with_params(optimizer))):
            muon = is_muon_leaf(leaf)
            lp = [p for p in own if p.requires_grad]
            wrong = [tuple(p.shape) for p in lp if (id(p) in mids) != (muon and p.numel() > SCALAR_MAX_NUMEL)]
            if wrong:
                raise RuntimeError(f"{path}: params disagree with the bucket classification: {wrong[:4]}")
            scale = self.muon.clip_scale if muon else self.adamw.clip_scale
            fn = getattr(leaf, "set_fused_clip_scale", None)
            if callable(fn):
                fn(scale)
            elif isinstance(leaf, MuonOptimizer):
                fz._attach_clip_scale_to_muon(leaf, scale)
            elif isinstance(leaf, CautiousAdamW):
                fz._attach_clip_scale_to_cadamw(leaf, scale)
            elif isinstance(leaf, OKLSOptimizer):
                fz._attach_clip_scale_to_okls(leaf, scale)
            else:
                raise RuntimeError(f"{path}: {type(leaf).__name__} has no fused clip_scale support")
            rep[path] = {"type": type(leaf).__name__, "bucket": "muon" if muon else "adamw", "n_params": len(lp)}
        self.muon.apply_scale = self.adamw.apply_scale = False
        return rep

    # -- ProgRes stage switches ------------------------------------------------------------------------------------
    @torch.no_grad()
    def reset_stats(self, hook_state: Any = None) -> None:
        """Fresh ZClip statistics for both buckets (G21-A2), e.g. at a `384^2 -> 512^2` or `T=8 -> T=16` ProgRes
        switch: step / step_buf = 0, mu = 0, var = 0.25, clip_scale = 1, total norm / sq accumulators and the 64
        hook slots = 0 -- exactly a fresh `ema_clip.FusedGPUZClip`, so the warm-up phase restarts. Every buffer is
        reset IN PLACE (the optimizers' fused Pass-1 kernels hold the `clip_scale` tensors by identity). A
        `decoupled_buckets=True` G14 hook state, if given, drops any partial per-bucket accumulation as well
        (`reset_step`: private Bsq sums, counters, fold flags). Call it between steps (after `opt.step()`)."""
        for z in (self.muon, self.adamw):
            z._step = 0
            z._step_buf.zero_()
            z._mu.zero_()
            z._var.fill_(0.25)
            z._total_norm_buf.zero_()
            z._clip_scale_buf.fill_(1.0)
            z._total_sq_buf.zero_()
            z._extra_sq_buf.zero_()
            z._bucket_sq_buf.zero_()
        self._total_norm_buf.zero_()
        self.last_path = "none"
        if hook_state is not None:
            if not getattr(hook_state, "decoupled_buckets", False):
                raise TypeError("reset_stats(hook_state=...) needs a decoupled_buckets=True G14 hook state")
            hook_state._dirty_gpu_accum = False
            hook_state.reset_step()

    # -- fork / rollback ------------------------------------------------------------------------------------------
    def fork_state(self) -> dict[str, dict[str, Any]]:
        """Per-side ZClip state (`_step`, `_step_buf`, `_mu`, `_var`, `_total_norm_buf`, `_clip_scale_buf`) as CPU
        copies. `load_fork_state` restores them in place (states saved before G21-A2 without the last two keys
        load as well)."""
        return {side: {a: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                       for a in self._FORK_ATTRS for v in (getattr(z, a),)}
                for side, z in (("muon", self.muon), ("adamw", self.adamw))}

    def load_fork_state(self, st: dict[str, dict[str, Any]]) -> None:
        for side, z in (("muon", self.muon), ("adamw", self.adamw)):
            for a in self._FORK_ATTRS:
                if a not in st[side]:
                    continue
                v = st[side][a]
                if isinstance(v, torch.Tensor):
                    getattr(z, a).copy_(v.to(getattr(z, a).device))
                else:
                    setattr(z, a, type(getattr(z, a))(v))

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
            g.copy_(torch.where(fin, g.clamp(-c, c), g))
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
            self.muon.finalize_from_hook_accum(self.muon_params, _SideView(hs, 0))
            self.adamw.finalize_from_hook_accum(self.adamw_params, _SideView(hs, 1))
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
            if poison is not None:
                z = torch.zeros((), device=self.device, dtype=torch.float64)
                t0 = (t0 if t0 is not None else z) + poison.to(self.device)
                t1 = (t1 if t1 is not None else z) + poison.to(self.device)
            if t0 is not None and t1 is not None:      # whole-step parity (same rule as `g18_seg_finish_kernel`)
                bad = ~(torch.isfinite(t0.float()) & torch.isfinite(t1.float()))
                qnan = torch.full((), float("nan"), device=self.device, dtype=torch.float64)
                t0, t1 = torch.where(bad, qnan, t0), torch.where(bad, qnan, t1)
            det_finalize(self.muon, t0)
            det_finalize(self.adamw, t1)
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


# =============================================================================
# Procedural hard batches (GPU, vectorised)
# =============================================================================

HARD_KINDS = ("multiobj_occ", "tiny_lookalike", "absent_reappear", "label_noise")


def _tri(u: torch.Tensor) -> torch.Tensor:
    """Triangle wave in [0, 1] (bouncing path)."""
    return (torch.remainder(u, 2.0) - 1.0).abs()


@torch.no_grad()
def make_hard_batch(kind: str, B: int, T: int, S: int, seed: int, dev: torch.device) -> dict[str, torch.Tensor]:
    """`frames` [B,T,3,S,S] bf16 (normalised), `prompt` [B,1,S,S], `targets` [B,T,1,S,S] float {0,1}.

    multiobj_occ     4 textured ellipses with look-alike colours; distractors drawn OVER the target + a sweeping
                     occluder bar (the target is partially or fully hidden on some frames)
    tiny_lookalike   tiny target (r ~ 1-2% of S) among 6 near-identical distractors
    absent_reappear  a wide occluder hides the target for several consecutive frames (verified-absent -> empty mask)
    label_noise      noise frames + random sparse targets (high loss: no learnable signal)"""
    g = torch.Generator(device=dev).manual_seed(int(seed))
    if kind == "label_noise":
        return {"frames": torch.randn(B, T, 3, S, S, device=dev, generator=g).to(torch.bfloat16),
                "prompt": (torch.rand(B, 1, S, S, device=dev, generator=g) > 0.7).float(),
                "targets": (torch.rand(B, T, 1, S, S, device=dev, generator=g) > 0.7).float()}
    K = {"multiobj_occ": 4, "tiny_lookalike": 7, "absent_reappear": 3}[kind]
    lin = (torch.arange(S, device=dev, dtype=torch.float32) + 0.5) / S
    yy, xx = lin.view(1, 1, S, 1), lin.view(1, 1, 1, S)
    bg = F.interpolate(torch.rand(B, 3, 9, 9, device=dev, generator=g), size=(S, S), mode="bicubic",
                       align_corners=False).clamp(0, 1)
    tex = F.interpolate(torch.rand(B * K, 3, 6, 6, device=dev, generator=g), size=(S, S), mode="bicubic",
                        align_corners=False).clamp(0, 1).view(B, K, 3, S, S)
    col0 = torch.rand(B, 1, 3, device=dev, generator=g) * 0.6 + 0.2
    col = (col0 + 0.08 * (torch.rand(B, K, 3, device=dev, generator=g) - 0.5)).clamp(0, 1)   # look-alikes
    if kind == "tiny_lookalike":
        r = torch.rand(B, K, 2, device=dev, generator=g) * 0.01 + 0.012
        r[:, 1:] = r[:, :1] * (1.0 + 0.2 * (torch.rand(B, K - 1, 2, device=dev, generator=g) - 0.5))
    else:
        r = torch.rand(B, K, 2, device=dev, generator=g) * 0.08 + 0.07
    p0 = torch.rand(B, K, 2, device=dev, generator=g)
    v = (torch.rand(B, K, 2, device=dev, generator=g) - 0.5) * 0.12
    occ_x0 = torch.rand(B, device=dev, generator=g) * 0.3
    occ_v = 0.04 + torch.rand(B, device=dev, generator=g) * 0.04
    occ_w = 0.45 if kind == "absent_reappear" else 0.22
    void_t = torch.randint(2, T, (B,), device=dev, generator=g)
    frames = torch.empty(B, T, 3, S, S, device=dev)
    targets = torch.empty(B, T, 1, S, S, device=dev)
    prompt = None
    for t in range(T):
        span = (1.0 - 2.0 * r)
        pos = r + _tri((p0 + v * t) * 1.0) * span                         # [B,K,2] in [r, 1-r]
        obj = (((yy - pos[..., 0, None, None]) / r[..., 0, None, None]) ** 2
               + ((xx - pos[..., 1, None, None]) / r[..., 1, None, None]) ** 2) <= 1.0   # [B,K,S,S]
        img = torch.roll(bg, shifts=(0, 3 * t), dims=(2, 3)).clone()
        for k in range(K):                                                 # target first: distractors occlude it
            ok = obj[:, k, None]
            img = torch.where(ok, 0.5 * tex[:, k] + 0.5 * col[:, k, :, None, None], img)
        ox0 = (occ_x0 + occ_v * t)[:, None, None, None]
        occl = (xx >= ox0) & (xx < ox0 + occ_w)
        tgt0 = obj[:, :1]
        if t == 0:
            occl = occl & ~tgt0                                            # the prompt frame shows the full object
            prompt = tgt0.float()
        img = torch.where(occl, torch.full_like(img, 0.12), img)
        vis = tgt0 & ~obj[:, 1:].any(dim=1, keepdim=True) & ~occl
        noisy = (void_t == t).view(B, 1, 1, 1)
        img = torch.where(noisy, (img + 0.7 * torch.rand(img.shape, device=dev, generator=g)).clamp(0, 1), img)
        frames[:, t] = img
        targets[:, t] = vis.float()
    frames = ((frames - 0.45) / 0.25).to(torch.bfloat16)
    return {"frames": frames, "prompt": prompt, "targets": targets}


# =============================================================================
# Part 1: diagnostic on the real 400M H4-K4
# =============================================================================


def _build_400m(dev: torch.device) -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs
    from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as G15

    base = G15.build_base(dev)
    cfg = fs.WalnutFastStackV1Config.up_to_rung("g14")
    base["stack"] = fs.apply_walnut_fast_stack_v1(base["model"], base["opt"], config=cfg)
    return base


def _forward_loss(model: Any, crit: Any, b: dict[str, torch.Tensor], dev: torch.device, *,
                  static_graph_guard: bool = False) -> torch.Tensor:
    """Production loss (G15 trainer order). `static_graph_guard` adds train_vos.py's `loss + 0.0 * x.sum()` anchors
    (L11376-11379) for the iter-corr pass-1 / uncertainty heads UNCONDITIONALLY: the Q4 S4 loss can drop that subgraph
    on some batches (observed on a tiny-target batch: `iter_corr.pass1_mask_head` / `unc_head` got no grad), which
    `DDP(static_graph=True)` rejects."""
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
        out = model(b["frames"], b["prompt"], return_aux=True)
        loss_vos, _ = crit(out["mask_logits"], b["targets"], occ_logits=out.get("occ_logits"),
                           aux_mask_logits=out.get("aux_mask_logits"), corr_aux_dict=out.get("corr_aux"),
                           pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"), unc_logits=out.get("unc_logits"),
                           return_metrics=False)
        aux = aux_acc.value(device=dev) / float(max(1, aux_acc.count))
        loss = loss_vos + aux
        if static_graph_guard:
            for k in ("pass1_mask_logits_s4", "unc_logits"):
                t = out.get(k)
                if isinstance(t, torch.Tensor):
                    loss = loss + 0.0 * t.float().sum()
        return loss


def _grad_sq(params: Sequence[torch.nn.Parameter]) -> torch.Tensor:
    """FP64 ||g_p||^2 per param (0 for a missing grad)."""
    out = torch.zeros(len(params), dtype=torch.float64, device=params[0].device)
    idx = [i for i, p in enumerate(params) if p.grad is not None]
    if idx:
        norms = torch._foreach_norm([params[i].grad.float() for i in idx])
        out[idx] = torch.stack([n.double() for n in norms]) ** 2
    return out


def _clone_zc(zc: Any) -> Any:
    ec = importlib.import_module("second_opt.vos.ema_clip")
    c = ec.FusedGPUZClip(zc.device, zmax=zc.zmax, alpha=zc.alpha, max_norm=zc.max_norm, min_norm=zc.min_norm,
                         warmup_steps=zc.warmup_steps, apply_scale=False, guard_nonfinite=zc.guard_nonfinite)
    c._step = zc._step
    for a in ("_step_buf", "_mu", "_var"):
        getattr(c, a).copy_(getattr(zc, a))
    return c


def run_diag(a: argparse.Namespace) -> dict[str, Any]:
    """Real-model norm-share diagnostic + Muon scale-growth stress probe + 1000x scalar-spike crush (single GPU)."""
    from second_opt.vos import ema_clip as ec
    from second_opt.vos.gmoe import accumulate_gmoe_packed_counts, alloc_gmoe_packed_counts, update_route_biases
    from second_opt.vos.gmoe import zero_gmoe_step_counts

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda", 0)
    t0 = time.time()
    base = _build_400m(dev)
    model, opt, crit, gmoe = base["model"], base["opt"], base["crit"], base["gmoe"]
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    names = [n for n, _ in named]
    params = [p for _, p in named]
    leaf_of: dict[int, str] = {}
    for path, leaf in optimizer_leaves(opt):
        for gr in leaf.param_groups:
            for p in gr["params"]:
                leaf_of[id(p)] = f"{path}:{type(leaf).__name__}"
    b0, b1, b2 = classify_params(opt, params)
    cls_of = {id(p): 0 for p in b0} | {id(p): 1 for p in b1} | {id(p): 2 for p in b2}
    cls_t = torch.tensor([cls_of[id(p)] for p in params], device=dev)
    zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    if not ec.attach_clip_scale_to_optimizer(opt, zc):
        raise RuntimeError("attach_clip_scale_to_optimizer failed")
    # shadow decoupled ZClip pair (same hyper-parameters), fed the same grads; never attached to the optimizer
    sh = G18DecoupledZClip(dev, muon_params=b0, adamw_params=b1, scalar_params=b2, scalar_clip=a.scalar_clip)
    tmpl = alloc_gmoe_packed_counts(gmoe, device=dev)
    gcounts = torch.zeros(tmpl.shape, device=dev, dtype=torch.int64)
    res: dict[str, Any] = {"build_s": round(time.time() - t0, 1), "n_params": len(params),
                           "numel_total": int(sum(p.numel() for p in params)),
                           "bucket_numel": {"muon": int(sum(p.numel() for p in b0)), "adamw": int(sum(p.numel() for p in b1)),
                                            "scalar": int(sum(p.numel() for p in b2))},
                           "bucket_n_params": {"muon": len(b0), "adamw": len(b1), "scalar": len(b2)},
                           "leaves": {path: type(leaf).__name__ for path, leaf in optimizer_leaves(opt)},
                           "steps": a.steps, "shapes": "8x8x512 (3 of 4 steps) + 4x16x512", "kinds": list(HARD_KINDS),
                           "regional_compile": False}
    share_rows, step_rows = [], []
    scal_idx = [i for i, p in enumerate(params) if cls_of[id(p)] == 2]
    absmax_scalar = torch.zeros(len(scal_idx), dtype=torch.float64, device=dev)
    gsum = torch.zeros(len(params), dtype=torch.float64, device=dev)
    smax = torch.zeros(len(params), dtype=torch.float64, device=dev)
    for step in range(a.steps):
        kind = HARD_KINDS[step % len(HARD_KINDS)]
        B, T, S = (4, 16, 512) if step % 4 == 3 else (8, 8, 512)
        bt = make_hard_batch(kind, B, T, S, seed=7919 * step + 17, dev=dev)
        opt.zero_grad(set_to_none=True)
        zero_gmoe_step_counts(gmoe, gcounts)
        loss = _forward_loss(model, crit, bt, dev)
        accumulate_gmoe_packed_counts(gmoe, gcounts)
        loss.backward()
        sq = _grad_sq(params)
        tot = sq.sum()
        share = sq / tot
        gsum += share
        smax = torch.maximum(smax, share)
        if scal_idx:
            absmax_scalar = torch.maximum(absmax_scalar, torch.stack(
                [params[i].grad.detach().abs().max().double() if params[i].grad is not None else
                 torch.zeros((), dtype=torch.float64, device=dev) for i in scal_idx]))
        bsh = torch.stack([share[cls_t == c].sum() for c in range(3)])
        zc.clip(params)
        det_compute_clip_scale(sh.muon, b0)
        det_compute_clip_scale(sh.adamw, b1)
        top = torch.topk(share, 3)
        row = {"step": step, "kind": kind, "shape": [B, T, S], "loss": float(loss.detach()),
               "gnorm": float(tot.sqrt()), "coupled_scale": float(zc.clip_scale),
               "decoupled_muon_norm": float(sh.muon.last_total_norm), "decoupled_muon_scale": float(sh.muon.clip_scale),
               "decoupled_adamw_norm": float(sh.adamw.last_total_norm), "decoupled_adamw_scale": float(sh.adamw.clip_scale),
               "bucket_share": [float(x) for x in bsh],
               "scalar_crush_factor": float((tot / (tot - sq[cls_t == 2].sum())).sqrt()),
               "top3": [(names[int(i)], round(float(v), 6)) for v, i in zip(top.values, top.indices)]}
        step_rows.append(row)
        opt.step()
        update_route_biases(gmoe, gcounts, bias_rate=float(getattr(gmoe[0], "bias_rate", 0.01)) if gmoe else 0.0,
                            freeze=False)
        if step % 5 == 0 or step == a.steps - 1:
            print(f"[diag] step {step} {kind} loss {row['loss']:.4f} |g| {row['gnorm']:.4f} share(m/a/s) "
                  f"{[round(x, 6) for x in row['bucket_share']]} scale c={row['coupled_scale']:.4f} "
                  f"m={row['decoupled_muon_scale']:.4f} a={row['decoupled_adamw_scale']:.4f}", flush=True)
    mean = (gsum / a.steps).cpu()
    smax_c = smax.cpu()
    order = torch.argsort(mean, descending=True)
    for i in order[:20].tolist():
        share_rows.append({"name": names[i], "numel": int(params[i].numel()), "shape": list(params[i].shape),
                           "bucket": ("muon", "adamw", "scalar")[cls_of[id(params[i])]], "leaf": leaf_of.get(id(params[i])),
                           "mean_share": float(mean[i]), "max_share": float(smax_c[i])})
    res["top20_mean_share"] = share_rows
    res["top20_max_share"] = [{"name": names[i], "numel": int(params[i].numel()), "max_share": float(smax_c[i]),
                               "mean_share": float(mean[i]), "bucket": ("muon", "adamw", "scalar")[cls_of[id(params[i])]]}
                              for i in torch.argsort(smax_c, descending=True)[:20].tolist()]
    res["scalars"] = [{"name": names[i], "shape": list(params[i].shape), "numel": int(params[i].numel()),
                       "leaf": leaf_of.get(id(params[i])), "value_absmean": float(params[i].detach().float().abs().mean()),
                       "mean_share": float(mean[i]), "max_share": float(smax_c[i]),
                       "grad_absmax_over_run": float(absmax_scalar[j])} for j, i in enumerate(scal_idx)]
    res["per_step"] = step_rows
    sc = [r["bucket_share"][2] for r in step_rows]
    res["summary"] = {
        "scalar_bucket_share_mean": sum(sc) / len(sc), "scalar_bucket_share_max": max(sc),
        "max_scalar_param_share": max((r["max_share"] for r in res["scalars"]), default=0.0),
        "max_scalar_crush_factor": max(r["scalar_crush_factor"] for r in step_rows),
        "coupled_clip_active_steps": sum(r["coupled_scale"] < 1.0 for r in step_rows),
        "muon_share_mean": sum(r["bucket_share"][0] for r in step_rows) / len(step_rows),
        "adamw_share_mean": sum(r["bucket_share"][1] for r in step_rows) / len(step_rows),
        "loss_first": step_rows[0]["loss"], "loss_last": step_rows[-1]["loss"],
        "nonfinite_steps": sum(not math.isfinite(r["gnorm"]) for r in step_rows)}
    res["spike_1000x"] = _spike_probe(model, crit, params, names, b0, b1, b2, cls_t, zc, sh, dev, a)
    res["stress_probe"] = _stress_probe(model, crit, params, names, b0, b2, cls_t, dev, a)
    res["wall_s"] = round(time.time() - t0, 1)
    return res


@torch.no_grad()
def _spike_probe(model: Any, crit: Any, params: list, names: list, b0: list, b1: list, b2: list, cls_t: torch.Tensor,
                 zc: Any, sh: G18DecoupledZClip, dev: torch.device, a: argparse.Namespace) -> dict[str, Any]:
    """One fresh hard batch; for each scalar param, a 1000x spike on its gradient. Coupled scale (exact ZClip on
    clones of the live state) vs the decoupled muon / adamw scales (clones of the shadow pair)."""
    with torch.enable_grad():
        for p in params:
            p.grad = None
        loss = _forward_loss(model, crit, make_hard_batch("multiobj_occ", 8, 8, 512, seed=99991, dev=dev), dev)
        loss.backward()
    saved = {id(p): p.grad.clone() for p in b2 if p.grad is not None}
    zref = _clone_zc(zc)
    zref.compute_clip_scale(params)
    ref_scale = float(zref.clip_scale)
    m_ref, a_ref = _clone_zc(sh.muon), _clone_zc(sh.adamw)
    det_compute_clip_scale(m_ref, b0)
    det_compute_clip_scale(a_ref, b1)
    rows = []
    for p in b2:
        if id(p) not in saved:
            continue
        i = next(j for j, q in enumerate(params) if q is p)
        p.grad.mul_(1000.0)
        z = _clone_zc(zc)
        z.compute_clip_scale(params)
        m, ad = _clone_zc(sh.muon), _clone_zc(sh.adamw)
        det_compute_clip_scale(m, b0)
        det_compute_clip_scale(ad, b1)
        rows.append({"name": names[i], "grad_absmax_spiked": float(p.grad.abs().max()),
                     "coupled_scale_ref": ref_scale, "coupled_scale_spiked": float(z.clip_scale),
                     "coupled_crush_pct": 100.0 * (1.0 - float(z.clip_scale) / ref_scale) if ref_scale > 0 else None,
                     "decoupled_muon_scale_delta": float(m.clip_scale) - float(m_ref.clip_scale),
                     "decoupled_adamw_scale_delta": float(ad.clip_scale) - float(a_ref.clip_scale),
                     "clamped_absmax": float(p.grad.clamp(-a.scalar_clip, a.scalar_clip).abs().max())})
        p.grad.copy_(saved[id(p)])
    rows.sort(key=lambda r: -(r["coupled_crush_pct"] or 0.0))
    return {"loss": float(loss), "coupled_scale_ref": ref_scale, "rows": rows,
            "max_coupled_crush_pct": max((r["coupled_crush_pct"] or 0.0) for r in rows) if rows else 0.0,
            "min_coupled_crush_pct": min((r["coupled_crush_pct"] or 0.0) for r in rows) if rows else 0.0,
            "max_abs_decoupled_scale_delta": max((max(abs(r["decoupled_muon_scale_delta"]),
                                                      abs(r["decoupled_adamw_scale_delta"])) for r in rows), default=0.0)}


def _stress_probe(model: Any, crit: Any, params: list, names: list, b0: list, b2: list, cls_t: torch.Tensor,
                  dev: torch.device, a: argparse.Namespace) -> dict[str, Any]:
    """Synthetic late-stage Muon scale growth: bucket-0 matrices x w (RMS growth, as after 10k+ Muon steps at
    production LR) and every numel <= 16 param shrunk to sign * gate. Grad shares over `a.probe_batches` hard batches
    (no optimizer step); the trained state is restored bit-exactly afterwards."""
    snap = {id(p): p.detach().clone() for p in b0 + b2}
    scal_idx = [k for k in range(len(params)) if int(cls_t[k]) == 2]
    configs = [(1.0, None), (8.0, None), (1.0, 0.005), (4.0, 0.02), (8.0, 0.005)]
    out = []
    try:
        for w, gate in configs:
            with torch.no_grad():
                for p in b0:
                    p.copy_(snap[id(p)] * w)
                for p in b2:
                    s0 = snap[id(p)]
                    p.copy_(s0 if gate is None else torch.where(s0 < 0, -gate, gate) * torch.ones_like(s0))
            rms = float(torch.sqrt(sum((p.detach().double() ** 2).sum() for p in b0) / sum(p.numel() for p in b0)))
            shares, tops, scal_max, nf = [], {}, {}, 0
            for j in range(a.probe_batches):
                for p in params:
                    p.grad = None
                kind = HARD_KINDS[j % len(HARD_KINDS)]
                loss = _forward_loss(model, crit, make_hard_batch(kind, 8, 8, 512, seed=31337 + j, dev=dev), dev)
                loss.backward()
                sq = _grad_sq(params)
                tot = sq.sum()
                if not bool(torch.isfinite(tot)):
                    nf += 1
                    continue
                sh_ = sq / tot
                shares.append([float(sh_[cls_t == c].sum()) for c in range(3)] + [float(tot.sqrt()), float(loss.detach())])
                for v, i in zip(*torch.topk(sh_, 5)):
                    tops[names[int(i)]] = max(tops.get(names[int(i)], 0.0), float(v))
                for k in scal_idx:
                    scal_max[names[k]] = max(scal_max.get(names[k], 0.0), float(sh_[k]))
            n = max(1, len(shares))
            top_scal = sorted(scal_max.items(), key=lambda x: -x[1])[:10]
            row = {"w_scale": w, "gate": gate, "muon_weight_rms": rms, "batches": len(shares), "nonfinite_batches": nf,
                   "share_mean": {k: sum(s[c] for s in shares) / n for c, k in enumerate(("muon", "adamw", "scalar"))},
                   "share_max": {k: max((s[c] for s in shares), default=0.0) for c, k in enumerate(("muon", "adamw", "scalar"))},
                   "gnorm_mean": sum(s[3] for s in shares) / n, "loss_mean": sum(s[4] for s in shares) / n,
                   "top_params_max_share": sorted(tops.items(), key=lambda x: -x[1])[:10],
                   "top_scalars_max_share": top_scal}
            out.append(row)
            print(f"[stress] w={w} gate={gate} share_mean={row['share_mean']} max={row['share_max']} nf={nf}", flush=True)
    finally:
        with torch.no_grad():
            for p in b0 + b2:
                p.copy_(snap[id(p)])
        for p in params:
            p.grad = None
    return {"configs": out, "batches_per_config": a.probe_batches}


# =============================================================================
# Part 2 gate: live 2-node RoCEv2 DDP on the 400M H4-K4 (launched by run_2node.sh)
# =============================================================================


def _count_collectives(fn: Any) -> dict[str, int]:
    """CPU-profiler census of the c10d collectives issued while `fn()` runs (one full training step)."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
        fn()
    cnt: dict[str, int] = {}
    for ev in prof.events():
        nm = ev.name
        if nm.startswith("nccl:") or nm.startswith("c10d::") or nm == "record_param_comms":
            cnt[nm] = cnt.get(nm, 0) + 1
    return cnt


def _n_collectives(cnt: dict[str, int] | None) -> int:
    """Collective launches (c10d ops / nccl ranges). `record_param_comms` is reported but not counted: the CPU profiler
    also attributes the previous step's in-flight callback-thread comms to it (it varies +-2 on one arm across ranks)."""
    return sum(v for k, v in (cnt or {}).items() if k.startswith("c10d::") or k.startswith("nccl:"))


def build_zero1_walnut_optimizer(model: Any, rank: int, ws: int) -> tuple[Any, Any]:
    """The production H4-K4 `hyb_norokls_normuon_v3` (`_build_h4k4_optimizer_and_loss` hyper-parameters) with REAL
    ZeRO-1 sharding: `build_sharding_plan(matrix_params, rank, ws)` + `shard_optimizer=True` (each rank's OKLS /
    NorMuon leaves hold only its owned matrices; `HybridOptimizer.step` all-gathers them). Native FP32 matrix
    sync (`enable_optimizer_speedups`' BF16 pipelined sync deliberately keeps owner masters unrounded while remote
    copies are BF16-rounded, i.e. replicas differ by design, so a bitwise cross-rank gate uses the FP32 path). The
    GMoE expert weights are whole-tensor sharded too and upstream syncs them owner FP32 -> BF16 on this path
    (`_CompositeAuxOptimizer`: `sync_parameters_async(comm_dtype=torch.bfloat16)`), which the gate checks exactly:
    non-owner copy == bf16(owner master), bitwise (`_zero1_classify_state`)."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.models import partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    part = partition_vos_model(model)
    sharding = build_sharding_plan(part.matrix_params, rank, ws)
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": 0.00105, "mlp_wd": 0.043, "mlp_ns_precond": "aol", "mlp_syrk_ns_mode": "auto", "aux_conv_lr": 0.001,
        "aux_conv_wd": 0.02, "aux_conv_ns_precond": "aol", "aux_corr_lr_scale": 1.5, "nesterov_alpha": 0.5,
        "sketch_seed": 42, "use_tma_syrk": True, "exact_cov_every": 1, "staggered_refresh": True, "refresh_freq": 20,
        "stag_max_chunks": 8, "schur_min_block": 256, "split_pole_streams": True, "max_refresh_streams": 2,
        "bg_staggered_refresh": True,
    }
    opt = create_vos_optimizer(name="hyb_norokls_normuon_v3", partition=part, sharding=sharding, lr=0.025, aux_lr=0.0011,
                               weight_decay=0.004, embed_weight_decay=0.027, betas=(0.9, 0.95), eps=1e-8,
                               shard_optimizer=ws > 1, kwargs=opt_kwargs)
    return opt, sharding


@torch.no_grad()
def _reset_ec_zclip(z: Any) -> None:
    """Coupled-arm twin of `G18DecoupledZClip.reset_stats` (fresh `ema_clip.FusedGPUZClip` statistics, in place)."""
    z._step = 0
    z._step_buf.zero_()
    z._mu.zero_()
    z._var.fill_(0.25)
    z._total_norm_buf.zero_()
    z._clip_scale_buf.fill_(1.0)
    z._total_sq_buf.zero_()
    z._extra_sq_buf.zero_()
    z._bucket_sq_buf.zero_()


def _zero1_stage(step: int, n: int) -> tuple[int, tuple[int, int, int]]:
    """ProgRes schedule of the ZeRO-1 gate: 384^2 T=8 -> 512^2 T=8 -> 512^2 T=16 (stage index, (B, T, S))."""
    s1, s2 = int(round(n * 0.4)), int(round(n * 0.73))
    if step < s1:
        return 0, (8, 8, 384)
    if step < s2:
        return 1, (8, 8, 512)
    return 2, (4, 16, 512)


def _host_ring_written_rows(*roots: Any) -> dict[int, int]:
    """``{id(ring._cpu_ring): rows written so far}`` for every pinned scalar staging ring (`_PinnedRing` /
    `_EventGuardedPinnedRing`: ``torch.empty`` host rows, a slot written only when its value changes, then copied to
    the device tensor the kernels read). Rows never written are uninitialised pinned memory, not state, so the
    cross-rank gate compares only the written rows (the device copies are compared in full anyway)."""
    import types as _types

    import torch.nn as nn

    out: dict[int, int] = {}
    seen: set[int] = set()

    def walk(x: Any, d: int) -> None:
        if d > 14 or id(x) in seen or x is None or isinstance(x, (torch.Tensor, str, bytes, int, float, bool)):
            return
        seen.add(id(x))
        if isinstance(x, (nn.Module, type, _types.FunctionType, _types.MethodType, _types.ModuleType)):
            return
        ring = getattr(x, "_cpu_ring", None) if hasattr(x, "__dict__") else None
        if isinstance(ring, torch.Tensor) and isinstance(getattr(x, "_slot", None), int) and ring.dim() >= 1:
            out[id(ring)] = min(int(x._slot), int(ring.shape[0]))
        if isinstance(x, dict):
            vals: Iterable[Any] = list(x.values())
        elif isinstance(x, (list, tuple, set)):
            vals = list(x)
        elif hasattr(x, "__dict__"):
            vals = list(vars(x).values())
        else:
            return
        for v in vals:
            walk(v, d + 1)

    for r in roots:
        walk(r, 0)
    return out


def _zero1_classify_state(model: Any, opt: Any, sharding: Any, state: dict[str, torch.Tensor], names: Sequence[str],
                          rank: int, ws: int, zc: Any = None) -> tuple[dict[str, str], dict[str, int]]:
    """Class of every cross-rank-compared ZeRO-1 state tensor (identical on every rank, NCCL-safe):

    * ``strict``     - must be bitwise identical on every rank (params, replicated optimizer state, ZClip);
    * ``rank_local`` - reachable from an optimizer leaf whose own-param set differs across ranks (a sharded OKLS /
      NorMuon / expert-AdamW leaf: flat buffers of the OWNED subset), unless its path names a param that the leaf holds
      on every rank (that per-param state stays strict) or the same tensor is also reachable from a replicated leaf or
      from the ZClip `zc` (shared hyper-parameter / step / `clip_scale` tensors stay strict);
    * ``comm``       - transient send / recv staging reachable from a `ShardingPlan` (rank-ordered views by design).

    Also returns ``{"param/<name>": owner_rank}`` for GMoE expert weights that upstream syncs FP32 -> BF16 (non-owner
    copy == bf16(owner master)), empty when that sync runs in FP32."""
    import types as _types

    import torch.distributed as dist
    import torch.nn as nn

    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13
    from second_opt.distributed import ShardingPlan, SplitPhaseShardingPlan

    pid = {id(p): n for n, p in model.named_parameters()}
    leaves = list(optimizer_leaves_with_params(opt))
    sig = {pth: sorted(pid.get(id(p), "?") for p in own) for pth, _lf, own in leaves}
    all_sig: list[Any] = [None] * ws
    dist.all_gather_object(all_sig, sig)
    id_cls: dict[int, str] = {}
    shared_ids: set[int] = set()                 # also reachable from a REPLICATED leaf or the ZClip -> stays strict
    replicated_in_sharded: set[str] = set()
    for pth, lf, _own in leaves:
        sub = [t for sp, t in T13.collect_train_state(model, lf, None).items() if not sp.startswith("param/")]
        if all(s.get(pth) == sig[pth] for s in all_sig):
            shared_ids.update(id(t) for t in sub)
            continue
        replicated_in_sharded |= set(sig[pth]).intersection(*(set(s.get(pth, [])) for s in all_sig))
        for t in sub:
            id_cls[id(t)] = "rank_local"
    if zc is not None:                           # e.g. the clip_scale buffers `attach` binds into every leaf
        shared_ids.update(id(t) for sp, t in T13.collect_train_state(model, None, zc).items() if not sp.startswith("param/"))
    for i in shared_ids:
        if id_cls.get(i) == "rank_local":
            del id_cls[i]
    plans: list[Any] = []
    seen: set[int] = set()

    def find(x: Any, d: int) -> None:
        if d > 14 or id(x) in seen or x is None or isinstance(x, (torch.Tensor, str, bytes, int, float, bool)):
            return
        seen.add(id(x))
        if isinstance(x, ShardingPlan):
            plans.append(x)
        if isinstance(x, (nn.Module, type, _types.FunctionType, _types.MethodType, _types.ModuleType)):
            return
        if isinstance(x, dict):
            vals: Iterable[Any] = list(x.values())
        elif isinstance(x, (list, tuple, set)):
            vals = list(x)
        elif hasattr(x, "__dict__"):
            vals = list(vars(x).values())
        else:
            return
        for v in vals:
            find(v, d + 1)

    find(opt, 0)
    find(sharding, 0)
    for pl in plans:
        for sp, t in T13.collect_train_state(model, pl, None).items():
            if not sp.startswith("param/"):
                id_cls[id(t)] = "comm"
    bf16_owner: dict[str, int] = {}
    gplan = getattr(sharding, "gmoe_expert_sharding", None)
    exp_fp32 = isinstance(sharding, SplitPhaseShardingPlan) and sharding.default_comm_dtype == torch.float32
    if gplan is not None and int(gplan.world_size) > 1 and not exp_fp32:
        for spec in gplan.all_specs:
            bf16_owner[f"param/{pid[id(spec.param)]}"] = int(gplan.owner_of[id(spec.param)])
    mine: dict[str, str] = {}
    for n in names:
        c = "strict" if n in bf16_owner else id_cls.get(id(state[n]), "strict")
        if c == "rank_local" and any(f"/{pn}/" in n + "/" for pn in replicated_in_sharded):
            c = "strict"
        mine[n] = c
    allc: list[Any] = [None] * ws
    dist.all_gather_object(allc, mine)
    out: dict[str, str] = {}
    for n in names:
        cs = {m.get(n, "strict") for m in allc}
        out[n] = "comm" if "comm" in cs else "rank_local" if "rank_local" in cs else "strict"
    return out, bf16_owner


def _gate_arm(arm: str, a: argparse.Namespace, dev: torch.device, rank: int, ws: int) -> dict[str, Any]:
    import gc

    import torch.distributed as dist
    import torch.nn as nn

    from gb300_speedup_lab.walnut_h4k4_lab import g13_det_muon_zclip_sm103 as G13
    from gb300_speedup_lab.walnut_h4k4_lab import g14_det_ddp_cpp_and_okls_sm103 as D
    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13
    from second_opt.vos import ema_clip as ec
    from second_opt.vos import train_vos as tv
    from second_opt.vos.gmoe import accumulate_gmoe_packed_counts, alloc_gmoe_packed_counts, update_route_biases
    from second_opt.vos.gmoe import zero_gmoe_step_counts

    torch._dynamo.reset()
    t_build = time.time()
    torch.manual_seed(0)
    base = _build_400m(dev)                      # walnut_fast_stack_v1 up to g14 (installs G13-A + G14-A)
    model, opt, crit, gmoe, h = base["model"], base["opt"], base["crit"], base["gmoe"], base["stack"]
    zero1 = bool(getattr(a, "zero1", False))
    sharding = None
    if zero1:                                    # real ZeRO-1 sharded optimizer replaces the unsharded build
        opt, sharding = build_zero1_walnut_optimizer(model, rank, ws)
    if not a.no_compile:
        from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

        apply_regional_compile(model, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=True,
                               patch_1x1_channels_last=False)
    for p in model.parameters():
        dist.broadcast(p.data, 0)
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[dev.index], static_graph=True, broadcast_buffers=False)
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    res: dict[str, Any] = {"arm": arm, "n_train": int(n_train), "regional_compile": not a.no_compile, "zero1": zero1}
    if zero1:
        names = {id(p): n for n, p in model.named_parameters()}
        owned = sorted(names[id(sp.param)] for sp in sharding.owned_specs)
        all_owned: list[Any] = [None] * ws
        dist.all_gather_object(all_owned, owned)
        union = set().union(*map(set, all_owned))
        res["zero1_sharding"] = {"owned_per_rank": [len(x) for x in all_owned],
                                 "disjoint": sum(len(x) for x in all_owned) == len(union),
                                 "union_equals_matrix_params": union == {names[id(sp.param)] for r in sharding.specs_by_rank for sp in r},
                                 "n_matrix_params": len(union)}
        loc = sum(1 for _pth, lf, own in optimizer_leaves_with_params(opt) if is_muon_leaf(lf) for _p in own)
        res["zero1_sharding"]["local_muon_leaf_params"] = int(loc)
    if arm == "decoupled":
        zc: Any = G18DecoupledZClip.from_optimizer(opt, params, dev, scalar_clip=a.scalar_clip)
        res["attach"] = zc.attach(opt)
        if zero1:                                # the classification is the global union on every rank
            loc_b0 = classify_params(opt, params, sync_ranks=False)[0]
            ids = [i for i, p in enumerate(params) if any(p is q for q in zc.muon_params)]
            all_ids: list[Any] = [None] * ws
            dist.all_gather_object(all_ids, ids)
            res["zero1_buckets"] = {"bucket0_identical_across_ranks": all(x == all_ids[0] for x in all_ids),
                                    "bucket0_global": len(zc.muon_params), "bucket0_local_unsynced": len(loc_b0)}
        st = D.register_g14_det_cpp_bf16_zclip_comm_hook(ddp, expected_trainable_numel=n_train, decoupled_buckets=True)
        st.zclip = zc
        res["bucket_numel_py"] = {"muon": int(sum(p.numel() for p in zc.muon_params)),
                                  "adamw": int(sum(p.numel() for p in zc.adamw_params)),
                                  "scalar": int(sum(p.numel() for p in zc.scalar_params))}
        res["scalar_clip"] = zc.scalar_clip
    else:
        zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        if not ec.attach_clip_scale_to_optimizer(opt, zc):
            raise RuntimeError("attach_clip_scale_to_optimizer(ema_clip zclip) failed")
        st = tv.register_bf16_zclip_comm_hook(ddp, expected_trainable_numel=n_train, prefer_cpp=True)
        st.zclip = zc
    res["hook_state_type"] = type(st).__name__
    res["decoupled_buckets"] = bool(getattr(st, "decoupled_buckets", False))
    try:
        res["verify"] = G13.g13_verify_ddp_deterministic(ddp)
    except RuntimeError as exc:
        res["verify"] = {"rejected": str(exc)[:200]}
    tmpl = alloc_gmoe_packed_counts(gmoe, device=dev)
    gar = torch.zeros((int(tmpl.numel()) + 1,), device=dev, dtype=torch.int64)
    gcounts = gar[:-1].view(tuple(tmpl.shape))
    bias_rate = float(getattr(gmoe[0], "bias_rate", 0.01)) if gmoe else 0.0
    res["build_s"] = round(time.time() - t_build, 1)

    def one_step(step: int) -> tuple[float, float, str]:
        kind = HARD_KINDS[step % len(HARD_KINDS)]
        if zero1:
            B, T, S = _zero1_stage(step, int(a.steps))[1]
        else:
            B, T, S = (4, 16, 512) if step % 4 == 3 else (8, 8, 512)
        b = make_hard_batch(kind, B, T, S, seed=1_000_003 * (rank + 1) + 7919 * step, dev=dev)   # per-rank data
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        opt.zero_grad(set_to_none=True)
        st.reset_step()
        zero_gmoe_step_counts(gmoe, gcounts)
        loss = _forward_loss(ddp, crit, b, dev, static_graph_guard=True)
        accumulate_gmoe_packed_counts(gmoe, gcounts)
        loss.backward()
        zc.clip(params, hook_state=st)
        opt.step()
        ok = torch.isfinite(loss.detach().reshape(()))
        gcounts.mul_(ok.to(torch.int64))
        gar[-1:].copy_((~ok).to(torch.int64).reshape(1))
        dist.all_reduce(gar, op=dist.ReduceOp.SUM)
        gcounts.mul_((gar[-1] == 0).to(gcounts.dtype))
        update_route_biases(gmoe, gcounts, bias_rate=bias_rate, freeze=False)
        e1.record()
        torch.cuda.synchronize()
        path = getattr(zc, "last_path", "hook" if (st.buckets_accumulated > 0 and not st.fallback_required) else "fallback")
        return e0.elapsed_time(e1), float(loss.detach()), path

    rows: list[dict[str, Any]] = []
    t_loop = time.time()
    scalar_rows: list[dict[str, Any]] = []
    resets: list[dict[str, Any]] = []
    for step in range(int(a.steps)):
        if zero1 and step > 0 and _zero1_stage(step, int(a.steps))[0] != _zero1_stage(step - 1, int(a.steps))[0]:
            # ProgRes stage switch: fresh ZClip statistics (between steps, after opt.step())
            if arm == "decoupled":
                zc.reset_stats(hook_state=st)
                fresh = all(int(z._step) == 0 and float(z._var) == 0.25 and float(z._mu) == 0.0 and float(z._clip_scale_buf) == 1.0
                            and float(z._bucket_sq_buf.abs().sum()) == 0.0 for z in (zc.muon, zc.adamw))
            else:
                _reset_ec_zclip(zc)
                fresh = int(zc._step) == 0 and float(zc._var) == 0.25
            resets.append({"before_step": step, "stage": _zero1_stage(step, int(a.steps))[1], "fresh_after_reset": bool(fresh)})
        if step == int(a.prof_step):
            box: dict[str, Any] = {}
            res["collectives_one_step"] = _count_collectives(lambda: box.setdefault("r", one_step(step)))
            ms, lv, path = box["r"]
        else:
            ms, lv, path = one_step(step)
        if zero1:
            _bts = _zero1_stage(step, int(a.steps))[1]
            shape_tag = f"{_bts[0]}x{_bts[1]}x{_bts[2]}"
        else:
            shape_tag = "4x16x512" if step % 4 == 3 else "8x8x512"
        rows.append({"step": step, "ms": round(ms, 3), "loss": lv, "path": path, "profiled": step == int(a.prof_step),
                     "shape": shape_tag,
                     "buckets": int(st.buckets_accumulated), "fallback": bool(st.fallback_required)})
        if arm == "decoupled":
            with torch.no_grad():
                gs = [p.grad for p in zc.scalar_params if p.grad is not None]
                mx = float(torch.stack([g.abs().max() for g in gs]).max()) if gs else 0.0
                at = int(sum(int((g.abs() == zc.scalar_clip).sum()) for g in gs))
            scalar_rows.append({"step": step, "scalar_grad_absmax": mx, "elements_at_clip": at,
                                "muon_scale": float(zc.muon.clip_scale), "adamw_scale": float(zc.adamw.clip_scale),
                                "muon_norm": float(zc.muon.last_total_norm), "adamw_norm": float(zc.adamw.last_total_norm)})
        else:
            scalar_rows.append({"step": step, "scale": float(zc.clip_scale), "norm": float(zc.last_total_norm)})
        if rank == 0 and (step % 10 == 0 or step == int(a.steps) - 1):
            print(f"[gate:{arm}] step {step} {ms:.1f} ms loss {lv:.4f} path {path} {scalar_rows[-1]}", flush=True)
    res["loop_s"] = round(time.time() - t_loop, 1)
    res["steps"] = rows
    res["progres_resets"] = resets
    if zero1:
        med: dict[str, Any] = {}
        for tag in sorted({r["shape"] for r in rows}):
            v = sorted(r["ms"] for r in rows if r["shape"] == tag and not r["profiled"])[2:]   # drop each stage's compile steps
            med[tag] = v[len(v) // 2] if v else None
        res["step_ms_median_by_stage"] = med
    res["clip_trace"] = scalar_rows
    warm = [r["ms"] for r in rows if r["step"] >= 10 and r["shape"] == "8x8x512" and not r["profiled"]]
    warm16 = [r["ms"] for r in rows if r["step"] >= 10 and r["shape"] == "4x16x512" and not r["profiled"]]
    res["step_ms_median_8x8"] = sorted(warm)[len(warm) // 2] if warm else None
    res["step_ms_median_4x16"] = sorted(warm16)[len(warm16) // 2] if warm16 else None
    res["hook_steps"] = sum(r["path"] == "hook" for r in rows)
    res["fallback_steps"] = sum(r["path"] != "hook" for r in rows)
    res["nonfinite_losses"] = sum(not math.isfinite(r["loss"]) for r in rows)
    res["max_bucket_idx"] = int(st.max_bucket_idx)
    if arm == "decoupled":
        cs = st._cpp_state
        keys = list(cs.plan_keys())
        infos = [cs.plan_info(k) for k in keys]
        tot = [0, 0, 0]
        for inf in infos:
            for c in range(3):
                tot[c] += int(inf["numel_cls"][c])
        res["plans"] = {"n": len(infos), "all_ok": all(bool(i["ok"]) for i in infos),
                        "why": sorted({str(i["why"]) for i in infos if not i["ok"]}),
                        "plan_builds": int(cs.plan_builds), "plan_failures": int(cs.plan_failures),
                        "numel_cls_total": {"muon": tot[0], "adamw": tot[1], "scalar": tot[2]},
                        "max_ctas": max(int(i["n_ctas"]) for i in infos) if infos else 0}
        res["plans"]["classes_match_python"] = res["plans"]["numel_cls_total"] == res["bucket_numel_py"]
        res["scalars_max_abs_over_run"] = max(r["scalar_grad_absmax"] for r in scalar_rows)
        res["scalar_elements_at_clip_total"] = sum(r["elements_at_clip"] for r in scalar_rows)
    # cross-rank bitwise state comparison (params + every reachable optimizer / zclip tensor)
    state = T13.collect_train_state(model, opt, zc)
    names = sorted(state)
    alln: list[Any] = [None] * ws
    dist.all_gather_object(alln, names)
    res["same_tensor_set"] = all(x == names for x in alln)
    if zero1:
        # ZeRO-1: the sharded OKLS / NorMuon state of a matrix lives on its owner only -> compare every tensor that
        # exists on ALL ranks (params, replicated optimizer state, zclip); the rank-local sharded state is reported
        common = set(alln[0]).intersection(*map(set, alln[1:]))
        # same NAME but rank-dependent SHAPE (e.g. flat optimizer buffers sized by the owned matrices) is rank-local
        # too: a broadcast of mismatched sizes would hang NCCL, so compare only tensors whose (shape, dtype) agree
        meta = {n: (tuple(state[n].shape), str(state[n].dtype)) for n in sorted(common)}
        allm: list[Any] = [None] * ws
        dist.all_gather_object(allm, meta)
        same_meta = {n for n in common if all(m[n] == meta[n] for m in allm)}
        res["zero1_rank_local_tensors"] = [len(set(x) - common) for x in alln]
        res["zero1_shape_differs_tensors"] = len(common - same_meta)
        res["zero1_shape_differs_examples"] = sorted(common - same_meta)[:8]
        res["zero1_common_tensors"] = len(same_meta)
        names = sorted(same_meta)
        z1_cls, bf16_owner = _zero1_classify_state(model, opt, sharding, state, names, rank, ws, zc)
        res["zero1_state_classes"] = {c: sum(v == c for v in z1_cls.values()) for c in ("strict", "rank_local", "comm")}
        res["zero1_state_class_examples"] = {c: sorted(n for n, v in z1_cls.items() if v == c)[:6]
                                             for c in ("rank_local", "comm")}
        res["zero1_bf16_synced_params"] = len(bf16_owner)
    else:
        z1_cls, bf16_owner = {}, {}
    bad_p, bad_s, bad_z, nan_t, cpu_t, rings, maxdiff = [], [], [], [], [], [], 0.0
    loc_diff: list[str] = []
    ring_ids = _host_ring_written_rows(opt, zc)
    my_rows = {n: ring_ids[id(state[n])] for n in names if id(state[n]) in ring_ids and state[n].is_floating_point()}
    all_rows: list[Any] = [None] * ws
    dist.all_gather_object(all_rows, my_rows)
    ring_cmp: list[str] = []
    for n in names:
        cls = z1_cls.get(n, "strict")
        if cls == "comm":                        # transient sharding send / recv staging views (rank-ordered by design)
            continue
        t = state[n].detach()
        if any(n in r for r in all_rows):        # pinned scalar staging ring: compare the WRITTEN rows only
            ks = [r.get(n, -1) for r in all_rows]
            if len(set(ks)) != 1:                # different write counts = the scalars diverged across ranks
                (loc_diff if cls == "rank_local" else bad_s).append(n)
                continue
            if ks[0] == 0:
                continue
            t = t[: ks[0]]
            ring_cmp.append(n)
        if n in bf16_owner:                      # ZeRO-1 GMoE expert param: upstream syncs owner FP32 -> BF16 copies
            own_r = bf16_owner[n]
            ref = t.clone()
            dist.broadcast(ref, own_r)
            want = ref if (rank == own_r or t.dtype == torch.bfloat16) else ref.to(torch.bfloat16).to(t.dtype)
            if not torch.equal(T13._bits(want), T13._bits(t)):
                bad_p.append(n)
                maxdiff = max(maxdiff, float(torch.nan_to_num((want.double() - t.double()).abs(), nan=float("inf")).max()))
            if bool(torch.isnan(t).any()):
                nan_t.append(n)
            continue
        if not t.is_cuda:                      # host-side state (compared on the GPU: NCCL broadcasts CUDA tensors only)
            if n.endswith("cpu_ring") and not t.is_floating_point():
                rings.append(n)                # pinned staging rings of per-process device ADDRESSES: rank-local, not state
                continue
            cpu_t.append(n)
            t = t.to(dev)
        ref = t.clone()
        dist.broadcast(ref, 0)
        if not torch.equal(T13._bits(ref), T13._bits(t)):
            if cls == "rank_local":              # sharded leaf state of the OWNED subset: differs across ranks by design
                loc_diff.append(n)
                continue
            (bad_p if n.startswith("param/") else bad_z if n.startswith("zclip") else bad_s).append(n)
            if t.is_floating_point():
                d = (ref.double() - t.double()).abs()
                maxdiff = max(maxdiff, float(torch.nan_to_num(d, nan=float("inf")).max()))
        if t.is_floating_point() and bool(torch.isnan(t).any()) and "stag_" not in n:
            nan_t.append(n)
    res.update({"n_tensors": len(names), "n_params": sum(n.startswith("param/") for n in names),
                "n_opt_tensors": sum(n.startswith("opt") for n in names),
                "n_zclip_tensors": sum(n.startswith("zclip") for n in names),
                "param_mismatch": len(bad_p), "opt_state_mismatch": len(bad_s), "zclip_mismatch": len(bad_z),
                "mismatch_examples": (bad_p + bad_s + bad_z)[:12], "max_abs_diff": maxdiff,
                "n_nan_tensors": len(nan_t), "nan_examples": nan_t[:8], "n_host_tensors": len(cpu_t),
                "host_tensor_examples": cpu_t[:8], "n_address_rings_excluded": len(rings),
                "address_ring_examples": rings[:8], "n_scalar_rings_written_rows_compared": len(ring_cmp)})
    if zero1:
        res["zero1_rank_local_same_shape_differ"] = len(loc_diff)
        res["zero1_rank_local_equal_anyway"] = sum(v == "rank_local" for v in z1_cls.values()) - len(loc_diff)
        res["zero1_rank_local_differ_examples"] = loc_diff[:8]
        res["mismatch_all"] = (bad_p + bad_s + bad_z)[:300]
    res["g14_status_stats"] = D.g14_status()["stats"]
    # teardown (DDP cannot unregister a hook: drop every reference, then uninstall the stack)
    h.uninstall()
    del ddp, st, zc, opt, model, crit, gmoe, base, state, params
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch._dynamo.reset()
    return res


def run_ddp2node(a: argparse.Namespace) -> dict[str, Any]:
    import torch.distributed as dist

    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(lr)
    dev = torch.device("cuda", lr)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    out: dict[str, Any] = {"rank": rank, "world_size": ws, "host": socket.gethostname(), "arms": {}}
    for arm in a.arms.split(","):
        out["arms"][arm] = _gate_arm(arm, a, dev, rank, ws)
        dist.barrier()
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, out)
    dist.barrier()
    dist.destroy_process_group()
    rec: dict[str, Any] = {"ranks": gathered}
    if rank == 0:
        dec = [g["arms"].get("decoupled") for g in gathered]
        cou = [g["arms"].get("coupled") for g in gathered]
        gate: dict[str, Any] = {}
        if all(dec):
            gate["decoupled_bit_mismatches"] = sum(d["param_mismatch"] + d["opt_state_mismatch"] + d["zclip_mismatch"]
                                                   for d in dec)
            gate["decoupled_max_abs_diff"] = max(d["max_abs_diff"] for d in dec)
            gate["decoupled_nan"] = sum(d["n_nan_tensors"] + d["nonfinite_losses"] for d in dec)
            gate["decoupled_all_hook_steps"] = all(d["fallback_steps"] == 0 for d in dec)
            gate["decoupled_plans_ok"] = all(d["plans"]["all_ok"] and d["plans"]["classes_match_python"] for d in dec)
            gate["verify_ok"] = all(bool(d["verify"].get("g13_hook")) for d in dec)
        if all(cou):
            gate["coupled_bit_mismatches"] = sum(c["param_mismatch"] + c["opt_state_mismatch"] + c["zclip_mismatch"]
                                                 for c in cou)
        if all(dec) and all(cou):
            gate["collectives_decoupled"] = [d.get("collectives_one_step") for d in dec]
            gate["collectives_coupled"] = [c.get("collectives_one_step") for c in cou]
            gate["extra_collectives"] = [_n_collectives(d.get("collectives_one_step"))
                                         - _n_collectives(c.get("collectives_one_step")) for d, c in zip(dec, cou)]
            gate["step_ms_8x8"] = {"decoupled": [d["step_ms_median_8x8"] for d in dec],
                                   "coupled": [c["step_ms_median_8x8"] for c in cou]}
            gate["step_ms_4x16"] = {"decoupled": [d["step_ms_median_4x16"] for d in dec],
                                    "coupled": [c["step_ms_median_4x16"] for c in cou]}
            if dec[0]["step_ms_median_8x8"] is not None and cou[0]["step_ms_median_8x8"] is not None:
                gate["overhead_ms_8x8_rank0"] = round(dec[0]["step_ms_median_8x8"] - cou[0]["step_ms_median_8x8"], 3)
        zero1_ok = True
        if getattr(a, "zero1", False) and all(dec):
            gate["zero1_buckets_identical"] = all(d["zero1_buckets"]["bucket0_identical_across_ranks"] for d in dec)
            gate["zero1_local_unsynced_bucket0"] = [d["zero1_buckets"]["bucket0_local_unsynced"] for d in dec]
            gate["zero1_global_bucket0"] = [d["zero1_buckets"]["bucket0_global"] for d in dec]
            gate["zero1_sharding"] = [d["zero1_sharding"] for d in dec]
            gate["zero1_rank_local_tensors"] = [d["zero1_rank_local_tensors"] for d in dec]
            gate["progres_resets"] = [d["progres_resets"] for d in dec]
            gate["zero1_state_classes"] = [d.get("zero1_state_classes") for d in dec]
            gate["zero1_bf16_synced_params"] = [d.get("zero1_bf16_synced_params") for d in dec]
            gate["zero1_rank_local_same_shape_differ"] = [d.get("zero1_rank_local_same_shape_differ") for d in dec]
            gate["zero1_rank_local_equal_anyway"] = [d.get("zero1_rank_local_equal_anyway") for d in dec]
            gate["step_ms_by_stage"] = {"decoupled": [d.get("step_ms_median_by_stage") for d in dec],
                                        "coupled": [c.get("step_ms_median_by_stage") for c in cou] if all(cou) else None}
            zero1_ok = bool(gate["zero1_buckets_identical"]
                            and all(z["disjoint"] and z["union_equals_matrix_params"] for z in gate["zero1_sharding"])
                            and all(len(r) == 2 and all(x["fresh_after_reset"] for x in r) for r in gate["progres_resets"])
                            and all(c is not None and c["strict"] >= d["n_params"]
                                    for c, d in zip(gate["zero1_state_classes"], dec))
                            and (not all(cou) or gate.get("coupled_bit_mismatches") == 0))
        gate["pass"] = bool(all(dec) and gate.get("decoupled_bit_mismatches") == 0
                            and gate.get("decoupled_max_abs_diff") == 0.0 and gate.get("decoupled_nan") == 0
                            and gate.get("decoupled_all_hook_steps") and gate.get("decoupled_plans_ok")
                            and gate.get("verify_ok") and all(x == 0 for x in gate.get("extra_collectives", [0]))
                            and zero1_ok)
        rec["gate"] = gate
        write_json("ddp2node_zero1" if getattr(a, "zero1", False) else "ddp2node", {**rec, "args": vars(a)}, a.json)
        print("G18_2NODE " + json.dumps(gate, default=str), flush=True)
    return rec


# =============================================================================
# CLI
# =============================================================================


def files_sha256() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    fs_ = [here / "g18_decoupled_zclip_sm103.py", here / "test_g18_decoupled_zclip_sm103.py",
           here / "g14_det_ddp_cpp_and_okls_sm103.py"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in fs_ if p.exists()}


def write_json(key: str, rec: dict[str, Any], path: str = OUT_JSON) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(p.read_text()) if p.exists() else {}
    rec = {**rec, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname(), "torch": torch.__version__,
           "g18_src_hash": g18_src_hash(), "files_sha256": files_sha256()}
    old[key] = rec
    p.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", default="diag", choices=["diag", "ddp2node"])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--probe-batches", type=int, default=8)
    ap.add_argument("--scalar-clip", type=float, default=DEFAULT_SCALAR_CLIP)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--arms", default="decoupled,coupled")
    ap.add_argument("--zero1", action="store_true", help="ddp2node: real ZeRO-1 sharded optimizer + ProgRes reset_stats switches")
    ap.add_argument("--prof-step", type=int, default=45)
    ap.add_argument("--json", default=OUT_JSON)
    a = ap.parse_args()
    if a.mode == "diag":
        res = run_diag(a)
        write_json("diag", res, a.json)
        print("G18_DIAG " + json.dumps({"summary": res["summary"], "top20": res["top20_mean_share"][:5],
                                        "spike_max_crush": res["spike_1000x"]["max_coupled_crush_pct"]}, default=str))
    else:
        run_ddp2node(a)


if __name__ == "__main__":
    main()
