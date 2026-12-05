#!/usr/bin/env python3
"""Task G14-A (P0, pre-Phase-6/7): zero-host-tax C++ deterministic DDP BF16 + ZClip comm hook, and OKLS staging-buffer
NaN fix.

Part 1 -- `register_g14_det_cpp_bf16_zclip_comm_hook` (drop-in for `second_opt.vos.ema_clip.register_bf16_zclip_comm_hook`)
  A cleanroom `torch.utils.cpp_extension.load_inline` c10d `CppCommHookInterface` (no Python per bucket):
    pack      bf16_rn(x * (1 / world_size))            -- bit-identical to the A5-cpp / A5-py pack
    allreduce c10d SUM on the BF16 scratch (async future)
    unpack    BF16 -> FP32 grad bucket (exact) + per-CTA sum(x^2) partials (fixed grid / fixed reduction tree)
    finish    1 CTA: FP64 fixed-order sum of the partials -> STORED into the bucket's private `Bsq[b]` and, for b < 63,
              its private ZClip slot (no atomics anywhere; buckets never share a write target, callbacks of different
              buckets run on different pool streams)
    fold      buckets >= 63 are folded into ZClip slot 63 in bucket-index order at CONSUMPTION time (the state's
              `uses_bucket_sq_buf` getter, read by `FusedGPUZClip.finalize_from_hook_accum` on the main stream after
              DDP has synchronised every callback stream)
  The state facade mirrors `ema_clip.DDPBF16ZClipCppHookState` (counters / reset / `zclip` setter). The hook logs
  `G13_HOOK_NAME`, so `g13_verify_ddp_deterministic` accepts it and still rejects A5-cpp / A5-py.

Part 2 -- OKLS staging-buffer NaN root cause + fix
  `OKLSOptimizer._ensure_stag_bg_buffers_` (okls.py L2895) allocates the background-refresh staging set
  (`stag_bg_{S,P,P_bf16,Q_bf16,s0,s0_rsqrt}_buf`) with `torch.empty` when a staggered slice is QUEUED (L2952). Only
  `stag_bg_S_buf` is written at queue time; the rest are written exclusively by the background body
  (`launch_pending_bg_refresh`, L3001). A trainer that never launches the background refresh (every lab harness, any
  step where the pending slice is discarded) drops the pending slice next step (L3885) and the staging buffers keep
  whatever bytes the caching allocator handed out -- uninitialised, frequently NaN bit patterns in the BF16 views
  (observed: 64,752 / 16,289 NaN payloads, constant across steps). They are never read in that mode, and in the
  launched mode they are fully overwritten before the commit, so step outputs are unaffected -- but the NaN payloads
  break NaN-sensitive state audits / checkpoint hygiene. The fix zero-initialises every staging buffer at the moment
  `_ensure_stag_bg_buffers_` (re)allocates it -- on the allocating stream, BEFORE the queue path records
  `stag_bg_s_ready_ev`, so a background refresh can never race the zeroing. Step outputs stay bit-identical (tested).
  `zero_init_okls_staging_buffers(optimizer)` zero-fills already-allocated staging buffers of existing optimizers
  (never erasing queued / in-flight background-refresh state: launched slots are skipped, a queued slot keeps
  its covariance snapshot `stag_bg_S_buf`).

API: `install_g14_det_ddp_cpp_and_okls()` / `uninstall_g14_det_ddp_cpp_and_okls()` (refcounted, buried-safe) + context
manager `g14_det_ddp_cpp_and_okls()`, `g14_status()`, `zero_init_okls_staging_buffers(optimizer)`,
`register_g14_det_cpp_bf16_zclip_comm_hook(...)`, `load_g14_ext()`. INSTALL BEFORE DDP / COMM-HOOK SETUP.
Install order with G13-A: `install_g13_det_muon_zclip()` FIRST, then `install_g14_det_ddp_cpp_and_okls()` (G14's C++
registrar layers over G13's Python one; uninstall in reverse). Installing G14 before G13 stays deterministic but G13's
Python hook then sits on top (no C++ speedup).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import os
import sys
import threading
import weakref
from pathlib import Path
from typing import Any

import torch

G14_EXT_DIR = Path(os.environ.get("G14_TORCH_EXT_DIR", "/home/catid/gb300_runs/alf_128m/cache/torch_ext_g14"))
MAX_BUCKETS = 4096
ZCLIP_SLOTS = 64
ZCLIP_SLOT_STRIDE = 32

# =============================================================================
# CUDA kernels (pure CUDA; also compiled standalone to PTX for the spill / barrier / atomics audit)
# =============================================================================

KERNELS_SRC = r"""
#include <cuda_bf16.h>
#include <stdint.h>

#define G14_THREADS 256

__device__ __forceinline__ float g14_warp_sum_f(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ double g14_warp_sum_d(double v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

// bf16_rn(x * inv_ws): bit-identical to the A5 packs (`__float2bfloat16_rn(src * inv_ws)` / Triton `.to(bf16)`).
extern "C" __global__ void __launch_bounds__(G14_THREADS) g14_pack_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, long long n, float inv_ws) {
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    dst[i] = __float2bfloat16_rn(src[i] * inv_ws);
  }
}

// BF16 -> FP32 (exact) + per-CTA sum(x^2). Fixed grid (a function of n only), fixed per-thread index set, fixed
// shuffle / shared-memory tree: the partial of every CTA is bitwise reproducible. No atomics.
extern "C" __global__ void __launch_bounds__(G14_THREADS) g14_unpack_partial_kernel(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, float* __restrict__ part, long long n) {
  __shared__ float smem[G14_THREADS / 32];
  const long long stride = (long long)gridDim.x * blockDim.x;
  float acc = 0.0f;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float x = __bfloat162float(src[i]);
    dst[i] = x;
    acc = __fmaf_rn(x, x, acc);
  }
  acc = g14_warp_sum_f(acc);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = acc;
  __syncthreads();
  float v = (threadIdx.x < G14_THREADS / 32) ? smem[threadIdx.x] : 0.0f;
  if (warp == 0) {
    v = g14_warp_sum_f(v);
    if (lane == 0) part[blockIdx.x] = v;
  }
}

// One CTA: FP64 fixed-order sum of `vals[lo:hi]` -> float; stored to out0 (and out1 when non-null).
extern "C" __global__ void __launch_bounds__(G14_THREADS) g14_fixed_sum_kernel(
    const float* __restrict__ vals, int lo, int hi, float* __restrict__ out0, float* __restrict__ out1) {
  __shared__ double smem[G14_THREADS / 32];
  double acc = 0.0;
  for (int i = lo + (int)threadIdx.x; i < hi; i += G14_THREADS) acc += (double)vals[i];
  acc = g14_warp_sum_d(acc);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = acc;
  __syncthreads();
  double v = (threadIdx.x < G14_THREADS / 32) ? smem[threadIdx.x] : 0.0;
  if (warp == 0) {
    v = g14_warp_sum_d(v);
    if (lane == 0) {
      const float s = (float)v;
      out0[0] = s;
      if (out1 != nullptr) out1[0] = s;
    }
  }
}
"""

HOST_SRC = r"""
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
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace g14 {

constexpr int kSlots = 64;
constexpr int kStride = 32;
constexpr int kThreads = 256;
constexpr int kMaxCtas = 1184;   // 148 SMs x 8 CTAs x 256 thr = full occupancy (fixed: grid depends on n only)
constexpr int kMaxBuckets = 4096;

inline int grid_ctas(int64_t n) {
  const int64_t per = (int64_t)kThreads * 8;
  int64_t c = (n + per - 1) / per;
  if (c < 1) c = 1;
  if (c > kMaxCtas) c = kMaxCtas;
  return (int)c;
}

void launch_pack(const at::Tensor& buf, at::Tensor& out, float inv_ws, cudaStream_t s) {
  const int64_t n = buf.numel();
  g14_pack_kernel<<<grid_ctas(n), kThreads, 0, s>>>(
      buf.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (long long)n, inv_ws);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_unpack_finish(const at::Tensor& val, at::Tensor& buf, at::Tensor& part, at::Tensor& bsq, int b_idx,
                          float* slot_ptr, cudaStream_t s) {
  const int64_t n = buf.numel();
  const int ctas = grid_ctas(n);
  g14_unpack_partial_kernel<<<ctas, kThreads, 0, s>>>(
      reinterpret_cast<const __nv_bfloat16*>(val.data_ptr<at::BFloat16>()), buf.data_ptr<float>(), part.data_ptr<float>(),
      (long long)n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  g14_fixed_sum_kernel<<<1, kThreads, 0, s>>>(part.data_ptr<float>(), 0, ctas, bsq.data_ptr<float>() + b_idx, slot_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct G14State {
  c10::intrusive_ptr<c10d::ProcessGroup> pg;
  at::Tensor bucket_sq_buf;   // ZClip (64, 32) float32 slots (undefined -> no norm accumulation)
  at::Tensor bsq;             // (kMaxBuckets,) float32 private per-bucket sums (allocated with bucket_sq_buf)
  int64_t expected_trainable_numel = 0;
  int world_size = 1;
  bool accum_norm_enabled = false;
  std::atomic<int64_t> buckets_accumulated{0};
  std::atomic<int64_t> accum_numel{0};
  std::atomic<int64_t> max_bucket_idx{-1};
  std::atomic<bool> fallback_required{false};
  std::atomic<bool> dirty_gpu_accum{false};
  std::atomic<bool> folded{false};      // fold at most once per step (idempotence vs. repeated getter reads)
  std::mutex mu;
  std::unordered_map<size_t, at::Tensor> scratch;
  std::unordered_map<size_t, at::Tensor> parts;

  G14State(c10::intrusive_ptr<c10d::ProcessGroup> process_group, std::optional<at::Tensor> bucket_sq, int64_t expected,
           int world_size_override)
      : pg(std::move(process_group)), expected_trainable_numel(expected) {
    world_size = world_size_override > 0 ? world_size_override : (pg ? pg->getSize() : 1);
    if (world_size < 1) world_size = 1;
    set_bucket_sq_buf(std::move(bucket_sq));
  }

  void set_bucket_sq_buf(std::optional<at::Tensor> b) {
    if (b.has_value() && b->defined() && b->numel() > 0) {
      TORCH_CHECK(b->is_cuda() && b->scalar_type() == at::kFloat && b->is_contiguous(),
                  "bucket_sq_buf must be contiguous CUDA float32");
      TORCH_CHECK(b->numel() >= kSlots * kStride, "bucket_sq_buf too small");
      bucket_sq_buf = *b;
      // private per-bucket sums: allocated + zeroed HERE on the caller's (main) stream, never lazily inside a
      // callback (a lazy zero-fill on one pool stream could race a sibling bucket's store on another pool stream)
      if (!bsq.defined() || bsq.device() != b->device()) bsq = at::zeros({kMaxBuckets}, b->options());
      accum_norm_enabled = true;
    } else {
      bucket_sq_buf = at::Tensor();
      accum_norm_enabled = false;
    }
  }

  void reset_step() {
    if (dirty_gpu_accum.exchange(false, std::memory_order_acq_rel)) {
      if (bucket_sq_buf.defined()) bucket_sq_buf.zero_();
    }
    // UNCONDITIONAL (G17-A1 #2): a successful ZClip finalize clears `dirty_gpu_accum` and zeroes only its 64 slots,
    // so the private per-bucket sums must be cleared here every step (stale Bsq[b] of a bucket that does not fire
    // next step -- fallback, DDP bucket rebuild -- could otherwise be folded into slot 63). 16 KiB memset, main stream.
    if (bsq.defined()) bsq.zero_();
    buckets_accumulated.store(0, std::memory_order_relaxed);
    accum_numel.store(0, std::memory_order_relaxed);
    max_bucket_idx.store(-1, std::memory_order_relaxed);   // per-step: a DDP bucket rebuild may shrink the count
    folded.store(false, std::memory_order_relaxed);
    fallback_required.store(false, std::memory_order_relaxed);
  }

  // Consumption-time fold of buckets >= 63 into ZClip slot 63 (bucket-index order), on the CURRENT stream.
  void fold_overflow() {
    const int64_t mx = max_bucket_idx.load(std::memory_order_acquire);
    if (mx < kSlots - 1 || !accum_norm_enabled || !bsq.defined()) return;
    // once per step: a second read after ZClip's finalize (which zeroes the 64 slots) must not re-dirty slot 63
    if (folded.exchange(true, std::memory_order_acq_rel)) return;
    c10::cuda::CUDAGuard g(bsq.device().index());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(bsq.device().index()).stream();
    float* slot63 = bucket_sq_buf.data_ptr<float>() + (int64_t)(kSlots - 1) * kStride;
    g14_fixed_sum_kernel<<<1, kThreads, 0, s>>>(bsq.data_ptr<float>(), kSlots - 1, (int)(mx + 1), slot63, nullptr);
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
    at::Tensor t = at::empty({ctas}, buf.options().dtype(at::kFloat));
    parts[b] = t;
    return t;
  }

  at::Tensor get_bsq() {
    std::lock_guard<std::mutex> l(mu);
    return bsq;
  }
};

class G14DetHook : public c10d::CppCommHookInterface<std::shared_ptr<G14State>> {
 public:
  explicit G14DetHook(std::shared_ptr<G14State> st) : c10d::CppCommHookInterface<std::shared_ptr<G14State>>(std::move(st)) {}
  ~G14DetHook() override = default;

  c10::intrusive_ptr<c10::ivalue::Future> runHook(c10d::GradBucket& bucket) override {
    at::Tensor buf = bucket.getBuffer();
    const size_t b_idx = bucket.getIndex();
    TORCH_CHECK(b_idx < (size_t)kMaxBuckets, "G14 det hook supports < 4096 DDP buckets");
    const int64_t n = buf.numel();
    const int ws = state_->world_size;
    const bool can_fast = buf.is_cuda() && buf.scalar_type() == at::kFloat && buf.is_contiguous() && n > 0;
    const c10::DeviceIndex dev = buf.is_cuda() ? buf.device().index() : -1;
    at::Tensor compressed;
    if (can_fast) {
      c10::cuda::CUDAGuard g(dev);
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
        [st, buf, compressed, b_idx, n, can_fast, dev](c10::ivalue::Future& parent)
            -> std::tuple<c10::IValue, std::vector<WeakStorage>> {
          const c10::IValue& v = parent.value();
          at::Tensor val;
          if (v.isTensorList()) val = v.toTensorList().get(0);
          else if (v.isList()) val = v.toList().get(0).toTensor();
          else val = v.toTensor();
          const bool can_unpack = can_fast && val.is_cuda() && val.device() == buf.device() &&
                                  val.scalar_type() == at::kBFloat16 && val.is_contiguous() && val.numel() == n;
          const bool accum = can_unpack && st->accum_norm_enabled && st->bucket_sq_buf.defined() &&
                             st->bucket_sq_buf.device() == buf.device() && st->bsq.defined();
          at::Tensor out = buf;
          if (accum) {
            c10::cuda::CUDAGuard g(dev);
            cudaStream_t s = at::cuda::getCurrentCUDAStream(dev).stream();
            at::Tensor part = st->get_part(b_idx, grid_ctas(n), buf);
            at::Tensor bsq = st->get_bsq();
            float* slot = (b_idx < (size_t)(kSlots - 1)) ? st->bucket_sq_buf.data_ptr<float>() + (int64_t)b_idx * kStride
                                                         : nullptr;
            launch_unpack_finish(val, out, part, bsq, (int)b_idx, slot, s);
            st->dirty_gpu_accum.store(true, std::memory_order_release);
            st->buckets_accumulated.fetch_add(1, std::memory_order_relaxed);
            st->accum_numel.fetch_add(n, std::memory_order_release);
            int64_t cur = st->max_bucket_idx.load(std::memory_order_relaxed);
            while ((int64_t)b_idx > cur && !st->max_bucket_idx.compare_exchange_weak(cur, (int64_t)b_idx)) {}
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

void register_hook(std::shared_ptr<c10d::Reducer> reducer, std::shared_ptr<G14State> st) {
  TORCH_CHECK(reducer != nullptr && st != nullptr && st->pg != nullptr, "reducer / state / pg must not be null");
  reducer->register_comm_hook(std::make_unique<G14DetHook>(std::move(st)));
}

// test helpers: run the exact pack / unpack+finish / fold kernels on the current stream
void t_pack(const at::Tensor& buf, at::Tensor out, double inv_ws) {
  c10::cuda::CUDAGuard g(buf.device().index());
  launch_pack(buf, out, (float)inv_ws, at::cuda::getCurrentCUDAStream(buf.device().index()).stream());
}
void t_unpack_finish(const at::Tensor& val, at::Tensor buf, at::Tensor part, at::Tensor bsq, int64_t b_idx,
                     std::optional<at::Tensor> slot) {
  c10::cuda::CUDAGuard g(buf.device().index());
  float* sp = (slot.has_value() && slot->defined()) ? slot->data_ptr<float>() : nullptr;
  launch_unpack_finish(val, buf, part, bsq, (int)b_idx, sp, at::cuda::getCurrentCUDAStream(buf.device().index()).stream());
}
int64_t t_grid_ctas(int64_t n) { return grid_ctas(n); }

}  // namespace g14

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace g14;
  m.attr("MAX_BUCKETS") = kMaxBuckets;
  // module_local: each (src-hash / arch) build of this extension registers its OWN G14State type, so two loaded
  // `.so`s never collide in pybind11's global type registry
  py::class_<G14State, std::shared_ptr<G14State>>(m, "G14State", py::module_local())
      .def(py::init<c10::intrusive_ptr<c10d::ProcessGroup>, std::optional<at::Tensor>, int64_t, int>(), py::arg("process_group"),
           py::arg("bucket_sq_buf") = std::nullopt, py::arg("expected_trainable_numel") = 0, py::arg("world_size") = 0)
      .def("reset_step", &G14State::reset_step)
      .def("fold_overflow", &G14State::fold_overflow)
      .def("set_bucket_sq_buf", &G14State::set_bucket_sq_buf, py::arg("bucket_sq_buf") = std::nullopt)
      .def_property_readonly("buckets_accumulated", [](const G14State& s) { return s.buckets_accumulated.load(); })
      .def_property_readonly("accum_numel", [](const G14State& s) { return s.accum_numel.load(); })
      .def_property_readonly("max_bucket_idx", [](const G14State& s) { return s.max_bucket_idx.load(); })
      .def_property_readonly("fallback_required", [](const G14State& s) { return s.fallback_required.load(); })
      .def_property_readonly("expected_trainable_numel", [](const G14State& s) { return s.expected_trainable_numel; })
      .def_property_readonly("world_size", [](const G14State& s) { return s.world_size; })
      .def_property("_dirty_gpu_accum", [](const G14State& s) { return s.dirty_gpu_accum.load(); },
                    [](G14State& s, bool v) { s.dirty_gpu_accum.store(v); })
      .def_readonly("bsq", &G14State::bsq);
  m.def("register_hook", &register_hook, py::arg("reducer"), py::arg("state"));
  m.def("t_pack", &t_pack);
  m.def("t_unpack_finish", &t_unpack_finish, py::arg("val"), py::arg("buf"), py::arg("part"), py::arg("bsq"), py::arg("b_idx"),
        py::arg("slot") = std::nullopt);
  m.def("t_grid_ctas", &t_grid_ctas);
}
"""

_EXT: Any = None
_EXT_LOCK = threading.Lock()


def g14_src_hash() -> str:
    return hashlib.sha256((KERNELS_SRC + HOST_SRC).encode()).hexdigest()[:16]


def load_g14_ext() -> Any:
    """Rank-safe (file-locked) `load_inline` build under `/home/.../cache/torch_ext_g14/<srchash>` for sm_103a."""
    global _EXT
    with _EXT_LOCK:
        if _EXT is not None:
            return _EXT
        import fcntl

        from torch.utils.cpp_extension import load_inline

        h = g14_src_hash()
        bdir = G14_EXT_DIR / f"g14_det_ddp_{h}"
        bdir.mkdir(parents=True, exist_ok=True)
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "10.3a"
        try:
            with open(bdir / ".build.lock", "w") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    _EXT = load_inline(
                        name=f"g14_det_ddp_{h}", cpp_sources=[""], cuda_sources=[KERNELS_SRC + HOST_SRC],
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


class G14DetBF16ZClipCppHookState:
    """Facade matching `ema_clip.DDPBF16ZClipCppHookState` (the attributes `FusedGPUZClip` / train_vos read).

    `decoupled_buckets=True` (G18-A, opt-in) swaps the C++ state for G18's decoupled 3-bucket state (separate
    extension: G14's `KERNELS_SRC` / `HOST_SRC` and their `.so` are untouched): the hook then reduces the Muon/OKLS and
    the AdamW/other norms into the two ZClips of a `G18DecoupledZClip` and clamps numel <= 16 scalars in place. The
    default `False` path is the unchanged G14-A code."""

    is_cpp_hook = True
    is_g14_deterministic = True

    def __init__(self, ext: Any, process_group: Any, *, expected_trainable_numel: int, zclip: Any = None, world_size: int = 0,
                 decoupled_buckets: bool = False) -> None:
        self._ext = ext
        self.process_group = process_group
        self._zclip = zclip
        self.decoupled_buckets = bool(decoupled_buckets)
        if self.decoupled_buckets:
            self._cpp_state = _g18().new_cpp_state(process_group, expected_trainable_numel=int(expected_trainable_numel),
                                                   world_size=int(world_size), zclip=zclip)
            return
        self._cpp_state = ext.G14State(process_group=process_group, bucket_sq_buf=self._slots(zclip),
                                       expected_trainable_numel=int(expected_trainable_numel), world_size=int(world_size))

    @staticmethod
    def _slots(z: Any) -> Any:
        return z._bucket_sq_buf if (z is not None and getattr(z, "device", torch.device("cpu")).type == "cuda"
                                     and hasattr(z, "_bucket_sq_buf")) else None

    @property
    def uses_bucket_sq_buf(self) -> bool:
        # read by `FusedGPUZClip.finalize_from_hook_accum` on the main stream right before it sums the 64 slots
        if self.decoupled_buckets:      # G18: both sides (each side's own fold also runs from `G18DecoupledZClip.clip`)
            self._cpp_state.fold_overflow(0)
            self._cpp_state.fold_overflow(1)
            return True
        self._cpp_state.fold_overflow()
        return True

    @property
    def zclip(self) -> Any:
        return self._zclip

    @zclip.setter
    def zclip(self, value: Any) -> None:
        if self.decoupled_buckets:
            _g18().bind_decoupled_zclip(self._cpp_state, value)
            self._zclip = value
            return
        self._zclip = value
        self._cpp_state.set_bucket_sq_buf(self._slots(value))

    @property
    def expected_trainable_numel(self) -> int:
        return int(self._cpp_state.expected_trainable_numel)

    @property
    def buckets_accumulated(self) -> int:
        return int(self._cpp_state.buckets_accumulated)

    @property
    def accum_numel(self) -> int:
        return int(self._cpp_state.accum_numel)

    @property
    def max_bucket_idx(self) -> int:
        return int(self._cpp_state.max_bucket_idx)

    @property
    def fallback_required(self) -> bool:
        return bool(self._cpp_state.fallback_required)

    @property
    def _dirty_gpu_accum(self) -> bool:
        return bool(self._cpp_state._dirty_gpu_accum)

    @_dirty_gpu_accum.setter
    def _dirty_gpu_accum(self, value: bool) -> None:
        self._cpp_state._dirty_gpu_accum = bool(value)

    def reset_step(self) -> None:
        self._cpp_state.reset_step()


def _g13() -> Any:
    from gb300_speedup_lab.walnut_h4k4_lab import g13_det_muon_zclip_sm103 as g13
    return g13


def _g18() -> Any:
    from gb300_speedup_lab.walnut_h4k4_lab import g18_decoupled_zclip_sm103 as g18
    return g18


_G13_MOD = "gb300_speedup_lab.walnut_h4k4_lab.g13_det_muon_zclip_sm103"


def _inactive_target() -> Any:
    """Where an inactive (buried / pass-through) G14 registrar delegates: G13's deterministic registrar while G13 is
    active with its comm-hook cover (it never delegates while active, so the chain terminates), else the TRUE original
    recorded once at the first install (never a foreign wrapper: no W -> ours -> W cycle). Only G13 is special-cased:
    any OTHER layered deterministic registrar sitting below a buried G14 is bypassed (the call reaches the true
    original, i.e. the A5 hook) -- `g13_verify_ddp_deterministic` catches that by hook name."""
    g13 = sys.modules.get(_G13_MOD)
    if g13 is not None and getattr(g13, "_ACTIVE", False) and getattr(g13, "_COVER_COMM_HOOK", True):
        f = g13.__dict__.get("g13_register_det_bf16_zclip_comm_hook")
        if callable(f) and f is not _SELF["registrar"]:
            return f
    return _REPLACED[_REG_KEY]


def _true_original(cur: Any) -> Any:
    """`cur` itself, or -- when `cur` is G13's registrar (canonical G13-then-G14 layering) -- the original G13 recorded."""
    g13 = sys.modules.get(_G13_MOD)
    if g13 is not None and cur is g13.__dict__.get("g13_register_det_bf16_zclip_comm_hook"):
        orig = getattr(g13, "_TRUE_ORIG_PY", {}).get(_REG_KEY)
        if orig is not None and orig is not _SELF.get("registrar"):
            return orig
    return cur


def register_g14_det_cpp_bf16_zclip_comm_hook(ddp_model: Any, *, expected_trainable_numel: int, zclip: Any = None,
                                              prefer_cpp: bool = True, decoupled_buckets: bool = False) -> Any:
    """Drop-in for `ema_clip.register_bf16_zclip_comm_hook`: registers the C++ deterministic hook while G14 is active
    (delegates to the function it replaced when inactive / buried).

    Fail-loud by design: while active, `prefer_cpp` is ignored (the C++ deterministic hook is the only accepted path)
    and an extension build / registration failure RAISES instead of warning and falling back to a non-deterministic
    hook like production does. `decoupled_buckets=True` (G18-A opt-in) registers G18's decoupled 3-bucket hook
    instead (bind a `G18DecoupledZClip` via `zclip=` or the state's `zclip` setter); it requires G14 to be active."""
    if not _ACTIVE:
        if decoupled_buckets:
            raise RuntimeError("decoupled_buckets=True requires install_g14_det_ddp_cpp_and_okls() to be active")
        return _inactive_target()(
            ddp_model, expected_trainable_numel=expected_trainable_numel, zclip=zclip, prefer_cpp=prefer_cpp)
    ext = load_g14_ext()
    if decoupled_buckets:
        st = G14DetBF16ZClipCppHookState(ext, ddp_model.process_group, expected_trainable_numel=expected_trainable_numel,
                                         zclip=zclip, decoupled_buckets=True)
        _g18().register_hook(ddp_model, st._cpp_state)
        _STATS["g18_decoupled_hooks_registered"] = _STATS.get("g18_decoupled_hooks_registered", 0) + 1
    else:
        st = G14DetBF16ZClipCppHookState(ext, ddp_model.process_group, expected_trainable_numel=expected_trainable_numel,
                                         zclip=zclip)
        ext.register_hook(ddp_model.reducer, st._cpp_state)
    g13 = _g13()
    logger_obj = getattr(ddp_model, "logger", None)
    if logger_obj is not None and hasattr(logger_obj, "_set_comm_hook_name"):
        logger_obj._set_comm_hook_name(g13.G13_HOOK_NAME)
    g13._DDP_REGISTRY[id(ddp_model)] = weakref.ref(st)
    _STATS["cpp_hooks_registered"] += 1
    return st


register_g14_det_cpp_bf16_zclip_comm_hook.__g14_registrar__ = True  # type: ignore[attr-defined]
# private reference (inside a container, so no other patcher's `sys.modules` alias walk can rebind it)
_SELF: dict[str, Any] = {"registrar": register_g14_det_cpp_bf16_zclip_comm_hook}


# =============================================================================
# Part 2: OKLS staging-buffer zero-init
# =============================================================================

STAG_BG_NAMES = ("stag_bg_S_buf", "stag_bg_P_buf", "stag_bg_P_bf16_buf", "stag_bg_Q_bf16_buf", "stag_bg_s0_buf",
                 "stag_bg_s0_rsqrt_buf")
STAG_CG_NAMES = ("stag_cg_S_buf", "stag_cg_P_buf", "stag_cg_P_bf16_buf", "stag_cg_Q_bf16_buf", "stag_cg_s0_buf",
                 "stag_cg_s0_rsqrt_buf")


def _okls() -> Any:
    return importlib.import_module("second_opt.optimizers.okls")


def _make_ensure_wrapper(orig: Any) -> Any:
    def _ensure_stag_bg_buffers_(self: Any, db: Any, *, M_sl: int, q_cnt: int) -> None:
        before = [getattr(db, n, None) for n in STAG_BG_NAMES]
        orig(self, db, M_sl=M_sl, q_cnt=q_cnt)
        if not _ACTIVE:
            return
        with torch.no_grad():
            for n, old in zip(STAG_BG_NAMES, before):
                t = getattr(db, n, None)
                if isinstance(t, torch.Tensor) and t is not old:
                    t.zero_()                         # freshly (re)allocated: zero on the allocating stream
                    _STATS["okls_staging_zeroed"] += 1

    _ensure_stag_bg_buffers_.__g14_wrapper__ = True  # type: ignore[attr-defined]
    _ensure_stag_bg_buffers_.__wrapped__ = orig      # type: ignore[attr-defined]
    return _ensure_stag_bg_buffers_


def _make_slice_refresh_wrapper(orig: Any) -> Any:
    """`_refresh_it_cancels_slice_` allocates the fork-join CUDA-graph staging set `stag_cg_*` INLINE (okls.py
    L2680-2694) with `torch.empty`. Every consumer of those buffers (the fork-join body + `_guarded_refresh_commit_`)
    runs inside this one call and is stream-ordered on the caller's current stream (refresh sub-streams are joined
    back with `wait_event` before the commit), so zeroing the freshly (re)allocated set right after the call -- on
    that same stream -- can never race a reader and leaves step outputs bit-identical. It removes the only
    never-written payload (`stag_cg_Q_bf16_buf` when `materialize_q=False`) and any later re-allocation."""

    def _refresh_it_cancels_slice_(self: Any, plan: Any, db: Any, *args: Any, **kwargs: Any) -> Any:
        before = [getattr(db, n, None) for n in STAG_CG_NAMES]
        out = orig(self, plan, db, *args, **kwargs)
        if _ACTIVE and not torch.cuda.is_current_stream_capturing():
            with torch.no_grad():
                for n, old in zip(STAG_CG_NAMES, before):
                    t = getattr(db, n, None)
                    if isinstance(t, torch.Tensor) and t is not old:
                        t.zero_()
                        _STATS["okls_staging_zeroed"] += 1
        return out

    _refresh_it_cancels_slice_.__g14_wrapper__ = True  # type: ignore[attr-defined]
    _refresh_it_cancels_slice_.__wrapped__ = orig      # type: ignore[attr-defined]
    return _refresh_it_cancels_slice_


def iter_okls_optimizers(optimizer: Any) -> list[Any]:
    """Every `OKLSOptimizer` reachable from `optimizer` (Hybrid / multi-optimizer trees), in discovery order."""
    okls = _okls()
    found: list[Any] = []
    seen: set[int] = set()

    def walk(o: Any, depth: int) -> None:
        if depth > 8 or id(o) in seen or isinstance(o, (torch.Tensor, str, bytes, int, float, bool, type(None))):
            return
        seen.add(id(o))
        if isinstance(o, okls.OKLSOptimizer):
            found.append(o)
            return
        if isinstance(o, (list, tuple)):
            for x in o:
                walk(x, depth + 1)
        elif isinstance(o, dict):
            for x in o.values():
                walk(x, depth + 1)
        elif hasattr(o, "__dict__") and not isinstance(o, torch.nn.Module):
            for x in vars(o).values():
                walk(x, depth + 1)

    walk(optimizer, 0)
    return found


def iter_okls_dim_buckets(optimizer: Any) -> list[Any]:
    """All `_DimBucket`s of every `OKLSOptimizer` reachable from `optimizer` (deduplicated, stable order)."""
    uniq: dict[int, Any] = {}
    for o in iter_okls_optimizers(optimizer):
        for plan in getattr(o, "_group_plans", {}).values():
            dbs = list(getattr(plan, "dim_buckets", []) or [])
            for mb in getattr(plan, "matrix_buckets", []) or []:
                dbs += [getattr(mb, side, None) for side in ("left_bucket", "right_bucket")]
            for db in dbs:
                if db is not None:
                    uniq.setdefault(id(db), db)
    return list(uniq.values())


@torch.no_grad()
def zero_init_okls_staging_buffers(optimizer: Any) -> int:
    """Zero the allocated OKLS staging buffers (`stag_bg_*`, `stag_cg_*`) of every dim bucket reachable from
    `optimizer` WITHOUT ever erasing queued or in-flight background-refresh state. Returns the number of buffers zeroed.

    `stag_bg_*` ownership (okls.py, read-only):
      queue   `_enqueue_bg_refresh_if_needed_` (only when pending is None): `stag_bg_S_buf.copy_(S[sl])` (the QUEUED
              covariance snapshot), records `stag_bg_s_ready_ev`, sets `pending(launched=False)`.
      launch  `launch_pending_bg_refresh`: bg stream `wait_event(s_ready_ev)`, READS `S_buf`, WRITES P / P_bf16 /
              Q_bf16 / s0 / s0_rsqrt (fully, before any read), records `stag_bg_done_ev`, sets `launched=True`.
      consume steady path (step start): pending -> None; if launched, wait `done_ev` + `_commit_stag_bg_slice_` (reads
              P / s0 / s0_rsqrt / P_bf16 / Q_bf16 on the main stream); unlaunched -> dropped (never read).
      drop    general path / `_invalidate_steady_graphs` / `close` / `on_precision_switch` (unlaunched only): pending ->
              None (launched ones are first joined with `wait_event(done_ev)`); `wait_bg_refresh` joins + `discard=True`
              but KEEPS the pending object.
    Hence, per bucket:
      pending LAUNCHED (incl. discard / joined): skipped entirely -- the bg stream may still write every buffer.
      pending QUEUED (launched=False): `stag_bg_S_buf` (the queued covariance, the slot's only live state) is NEVER
              touched; the bg OUTPUT buffers (P, P_bf16, Q_bf16, s0, s0_rsqrt -- written by the bg body before any read)
              and `stag_cg_*` are zeroed on the current stream ordered after `s_ready_ev` (current stream waits on it)
              and `s_ready_ev` is re-recorded after the zeroing, so a later `launch_pending_bg_refresh` (whose bg
              stream waits on the latest record) can never race the zero-fill. No `s_ready_ev` -> left untouched.
      no pending: every staging buffer is free scratch (fully re-written before its next read) -> zeroed.
    `stag_cg_*` is written and consumed inside one `_refresh_it_cancels_slice_` call (never pending state).
    Step outputs are unchanged (tested bitwise, incl. zero-init between queue and launch)."""
    n = 0
    for db in iter_okls_dim_buckets(optimizer):
        pend = getattr(db, "stag_bg_pending", None)
        if pend is not None and getattr(pend, "launched", False):
            continue
        names = STAG_BG_NAMES + STAG_CG_NAMES
        if pend is not None:
            names = tuple(nm for nm in names if nm != "stag_bg_S_buf")       # the queued covariance stays intact
        ts = [t for t in (getattr(db, nm, None) for nm in names) if isinstance(t, torch.Tensor) and t.numel()]
        if not ts:
            continue
        ev = cur = None
        if pend is not None and any(t.is_cuda for t in ts):
            ev = getattr(db, "stag_bg_s_ready_ev", None)
            if ev is None:
                continue                                     # cannot order vs a later launch: leave untouched
            cur = torch.cuda.current_stream(next(t for t in ts if t.is_cuda).device)
            cur.wait_event(ev)
        for t in ts:
            t.zero_()
        n += len(ts)
        if ev is not None:
            ev.record(cur)
    return n


def okls_staging_nan_report(optimizer: Any) -> dict[str, int]:
    """name -> #NaN over every allocated staging + persistent factor buffer (device sync: diagnostics only)."""
    out: dict[str, int] = {}
    for i, db in enumerate(iter_okls_dim_buckets(optimizer)):
        for name in STAG_BG_NAMES + STAG_CG_NAMES + ("S", "P", "P_bf16", "Q_bf16", "s0", "s0_rsqrt"):
            t = getattr(db, name, None)
            if isinstance(t, torch.Tensor) and t.is_floating_point() and t.numel():
                out[f"db{i}.{name}"] = int(torch.isnan(t).sum())
    return out


# =============================================================================
# Patcher (refcounted, buried-safe)
# =============================================================================

_LOCK = threading.RLock()
_REFS = 0
_ACTIVE = False
_BURIED = False
_PATCHES: list[tuple[Any, str, Any, Any]] = []
_REPLACED: dict[tuple[str, str], Any] = {}
_STATS = {"cpp_hooks_registered": 0, "okls_staging_zeroed": 0}
_WRAPPERS: dict[str, Any] = {}
_REG_KEY = ("second_opt.vos.ema_clip", "register_bf16_zclip_comm_hook")
_BURIED_KEYS: set[tuple[str, str]] = set()


def install_g14_det_ddp_cpp_and_okls() -> int:
    """Activate (refcounted): C++ deterministic comm-hook registration + OKLS staging zero-init. Returns refcount."""
    global _REFS, _ACTIVE, _BURIED
    with _LOCK:
        if _REFS == 0:
            ec = importlib.import_module("second_opt.vos.ema_clip")
            ours = _SELF["registrar"]
            cur = getattr(ec, "register_bf16_zclip_comm_hook")
            rec = _REPLACED.get(_REG_KEY)
            if _REG_KEY in _BURIED_KEYS and rec is not None and cur is not rec and cur is not ours:
                # buried (a foreign wrapper still delegates to us): never re-record the original from the wrapper and
                # never rebind the wrapper's slot -- only slots that went back to the recorded original are re-bound.
                # The key STAYS buried until ema_clip's slot is seen holding the recorded original (or ours) again.
                target = rec
            else:
                _BURIED_KEYS.discard(_REG_KEY)
                target = cur                              # may be G13's deterministic Python registrar (layering)
                if cur is not ours and rec is None:
                    _REPLACED[_REG_KEY] = _true_original(cur)   # recorded ONCE, never re-recorded (#2465 / #2472)
                elif rec is None:
                    raise RuntimeError("G14 registrar installed without a recorded original")
            if target is not ours:
                def_mod, def_name = getattr(target, "__module__", None), getattr(target, "__name__", None)
                for m in list(sys.modules.values()):
                    d = getattr(m, "__dict__", None)
                    if not isinstance(d, dict):
                        continue
                    mname = getattr(m, "__name__", None)
                    for name, val in list(d.items()):
                        if val is not target:
                            continue
                        # leave a layered registrar's own definition site alone (e.g. G13's module global), so its
                        # owner keeps seeing its own function; ema_clip's public slot is always patched
                        if mname == def_mod and name == def_name and mname != _REG_KEY[0]:
                            continue
                        setattr(m, name, ours)
                        _PATCHES.append((m, name, target, ours))
            okls = _okls()
            for meth, factory in (("_ensure_stag_bg_buffers_", _make_ensure_wrapper),
                                  ("_refresh_it_cancels_slice_", _make_slice_refresh_wrapper)):
                cur_e = okls.OKLSOptimizer.__dict__.get(meth, getattr(okls.OKLSOptimizer, meth))
                _BURIED_KEYS.discard(("OKLSOptimizer", meth))
                if getattr(cur_e, "__g14_wrapper__", False):
                    continue
                w = _WRAPPERS.get(meth)
                if w is None or w.__wrapped__ is not cur_e:
                    w = factory(cur_e)
                    _WRAPPERS[meth] = w
                setattr(okls.OKLSOptimizer, meth, w)
                _PATCHES.append((okls.OKLSOptimizer, meth, cur_e, w))
            _ACTIVE = True
            _BURIED = bool(_BURIED_KEYS)
        _REFS += 1
        return _REFS


def uninstall_g14_det_ddp_cpp_and_okls() -> int:
    """Deactivate (refcounted). Restores names that still hold G14 objects; re-wrapped ones stay as pass-throughs.
    C++ hooks already registered on DDP models stay deterministic (DDP cannot unregister a hook)."""
    global _REFS, _ACTIVE, _BURIED
    with _LOCK:
        if _REFS == 0:
            return 0
        _REFS -= 1
        if _REFS == 0:
            _ACTIVE = False
            for owner, name, orig, ours in _PATCHES:
                if getattr(owner, name, None) is ours:
                    setattr(owner, name, orig)
                else:
                    _BURIED = True
                    _BURIED_KEYS.add(_REG_KEY if ours is _SELF["registrar"]
                                     else ("OKLSOptimizer", name))
            _PATCHES.clear()
        return _REFS


@contextlib.contextmanager
def g14_det_ddp_cpp_and_okls() -> Any:
    install_g14_det_ddp_cpp_and_okls()
    try:
        yield g14_status()
    finally:
        uninstall_g14_det_ddp_cpp_and_okls()


def g14_status() -> dict[str, Any]:
    with _LOCK:
        return {"active": _ACTIVE, "refs": _REFS, "buried": _BURIED, "ext_loaded": _EXT is not None, "src_hash": g14_src_hash(),
                "patched": sorted({(getattr(o, "__name__", "?"), n) for o, n, _a, _b in _PATCHES}), "stats": dict(_STATS)}


__all__ = ["install_g14_det_ddp_cpp_and_okls", "uninstall_g14_det_ddp_cpp_and_okls", "g14_det_ddp_cpp_and_okls", "g14_status",
           "zero_init_okls_staging_buffers", "okls_staging_nan_report", "iter_okls_dim_buckets", "iter_okls_optimizers",
           "register_g14_det_cpp_bf16_zclip_comm_hook", "load_g14_ext", "G14DetBF16ZClipCppHookState", "KERNELS_SRC",
           "HOST_SRC", "g14_src_hash"]
