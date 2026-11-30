// src/second_opt/vos/csrc/ddp_bf16_zclip_hook.cu
// Gen 10A Lever 4 (A5-cpp): Zero-GIL C++/CUDA c10d::CppCommHookInterface
// Fused BF16 DDP AllReduce + 128B-padded per-bucket FusedGPUZClip norm^2 accumulation.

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

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace second_opt::vos {

static constexpr int kMaxBucketSlots = 64;
static constexpr int kSlotStrideF32 = 32;  // 128 B cache-line padding per bucket slot
static constexpr int kThreadsPerBlock = 256;
static constexpr int kMaxCtas = 592;  // Exact 4 CTAs/SM across 148 B300 SMs (zero tail wave!)

namespace {

// -----------------------------------------------------------------------------
// CUDA Kernel 1: Vectorized FP32 -> BF16 pack with 1/world_size scaling (FP32)
// -----------------------------------------------------------------------------
__global__ void fp32_to_bf16_scale_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t n_el,
    float inv_world_size) {
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  if (aligned16) {
    const int64_t n_vec8 = n_el >> 3;
    const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
    uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst);
    for (int64_t i = tid; i < n_vec8; i += stride) {
      const float4 a = src4[2 * i];
      const float4 b = src4[2 * i + 1];
      const __nv_bfloat162 h0 = __float22bfloat162_rn(
          make_float2(a.x * inv_world_size, a.y * inv_world_size));
      const __nv_bfloat162 h1 = __float22bfloat162_rn(
          make_float2(a.z * inv_world_size, a.w * inv_world_size));
      const __nv_bfloat162 h2 = __float22bfloat162_rn(
          make_float2(b.x * inv_world_size, b.y * inv_world_size));
      const __nv_bfloat162 h3 = __float22bfloat162_rn(
          make_float2(b.z * inv_world_size, b.w * inv_world_size));
      uint4 out;
      out.x = *reinterpret_cast<const uint32_t*>(&h0);
      out.y = *reinterpret_cast<const uint32_t*>(&h1);
      out.z = *reinterpret_cast<const uint32_t*>(&h2);
      out.w = *reinterpret_cast<const uint32_t*>(&h3);
      dst4[i] = out;
    }
    const int64_t tail_start = n_vec8 << 3;
    for (int64_t i = tail_start + tid; i < n_el; i += stride) {
      dst[i] = __float2bfloat16_rn(src[i] * inv_world_size);
    }
  } else {
    for (int64_t i = tid; i < n_el; i += stride) {
      dst[i] = __float2bfloat16_rn(src[i] * inv_world_size);
    }
  }
}

// -----------------------------------------------------------------------------
// CUDA Kernel 2: Vectorized BF16 -> FP32 unpack + private-slot norm^2 reduction
// -----------------------------------------------------------------------------
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

template <bool kAccumNorm>
__global__ void bf16_unpack_norm_sq_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    float* __restrict__ bucket_sq_slot,
    int64_t n_el) {
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  float thread_sq = 0.0f;

  if (aligned16) {
    const int64_t n_vec8 = n_el >> 3;
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(src);
    float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
    for (int64_t i = tid; i < n_vec8; i += stride) {
      const uint4 in = src4[i];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.w));
      dst4[2 * i] = make_float4(f0.x, f0.y, f1.x, f1.y);
      dst4[2 * i + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
      if constexpr (kAccumNorm) {
        thread_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y
                   + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
    }
    const int64_t tail_start = n_vec8 << 3;
    for (int64_t i = tail_start + tid; i < n_el; i += stride) {
      const float x = __bfloat162float(src[i]);
      dst[i] = x;
      if constexpr (kAccumNorm) {
        thread_sq += x * x;
      }
    }
  } else {
    for (int64_t i = tid; i < n_el; i += stride) {
      const float x = __bfloat162float(src[i]);
      dst[i] = x;
      if constexpr (kAccumNorm) {
        thread_sq += x * x;
      }
    }
  }

  if constexpr (kAccumNorm) {
    __shared__ float smem[kThreadsPerBlock / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float wsum = warp_reduce_sum(thread_sq);
    if (lane == 0) {
      smem[warp] = wsum;
    }
    __syncthreads();
    if (warp == 0) {
      float bsum = (lane < (kThreadsPerBlock / 32)) ? smem[lane] : 0.0f;
      bsum = warp_reduce_sum(bsum);
      if (lane == 0) {
        atomicAdd(bucket_sq_slot, bsum);
      }
    }
  }
}

inline int compute_grid_ctas(int64_t n_el) {
  const int64_t elems_per_cta = static_cast<int64_t>(kThreadsPerBlock) * 8;
  int64_t ctas = (n_el + elems_per_cta - 1) / elems_per_cta;
  if (ctas < 1) ctas = 1;
  if (ctas > kMaxCtas) ctas = kMaxCtas;
  return static_cast<int>(ctas);
}

}  // namespace

// -----------------------------------------------------------------------------
// Shared Hook State (Python-inspectable via pybind11; lock-free step counters)
// -----------------------------------------------------------------------------
struct DDPBF16ZClipCppState {
  c10::intrusive_ptr<c10d::ProcessGroup> pg;
  at::Tensor bucket_sq_buf;  // (kMaxBucketSlots, kSlotStrideF32) float32 on GPU (or empty if no zclip)
  int64_t expected_trainable_numel = 0;
  int world_size = 1;
  bool accum_norm_enabled = false;

  // Lock-free per-step counters read by Python at post-backward finalize (0 GPU syncs!)
  std::atomic<int64_t> buckets_accumulated{0};
  std::atomic<int64_t> accum_numel{0};
  std::atomic<bool> fallback_required{false};
  std::atomic<bool> dirty_gpu_accum{false};

  std::mutex scratch_mu;
  std::unordered_map<size_t, at::Tensor> scratch_by_bucket;

  DDPBF16ZClipCppState(
      c10::intrusive_ptr<c10d::ProcessGroup> process_group,
      std::optional<at::Tensor> bucket_sq_opt,
      int64_t expected_numel,
      int world_size_override)
      : pg(std::move(process_group)),
        expected_trainable_numel(expected_numel) {
    world_size = (world_size_override > 0) ? world_size_override : (pg ? pg->getSize() : 1);
    if (world_size < 1) world_size = 1;
    set_bucket_sq_buf(std::move(bucket_sq_opt));
  }

  void set_bucket_sq_buf(std::optional<at::Tensor> bucket_sq_opt) {
    if (bucket_sq_opt.has_value() && bucket_sq_opt->defined() && bucket_sq_opt->numel() > 0) {
      TORCH_CHECK(bucket_sq_opt->is_cuda() && bucket_sq_opt->scalar_type() == at::kFloat,
                  "bucket_sq_buf must be contiguous CUDA float32");
      TORCH_CHECK(bucket_sq_opt->numel() >= kMaxBucketSlots * kSlotStrideF32,
                  "bucket_sq_buf too small");
      bucket_sq_buf = bucket_sq_opt->contiguous();
      accum_norm_enabled = true;
    } else {
      bucket_sq_buf = at::Tensor();
      accum_norm_enabled = false;
    }
  }

  void reset_step() {
    if (dirty_gpu_accum.exchange(false, std::memory_order_acq_rel)) {
      if (bucket_sq_buf.defined() && bucket_sq_buf.is_cuda()) {
        bucket_sq_buf.zero_();
      }
    }
    buckets_accumulated.store(0, std::memory_order_relaxed);
    accum_numel.store(0, std::memory_order_relaxed);
    fallback_required.store(false, std::memory_order_relaxed);
  }

  at::Tensor get_bf16_scratch(size_t bucket_idx, const at::Tensor& buf) {
    std::lock_guard<std::mutex> g(scratch_mu);
    auto it = scratch_by_bucket.find(bucket_idx);
    if (it != scratch_by_bucket.end() &&
        it->second.numel() == buf.numel() &&
        it->second.device() == buf.device()) {
      return it->second;
    }
    auto opts = buf.options().dtype(at::kBFloat16);
    at::Tensor scratch = at::empty(buf.sizes(), opts);
    scratch_by_bucket[bucket_idx] = scratch;
    return scratch;
  }
};

// -----------------------------------------------------------------------------
// Zero-GIL c10d::CppCommHookInterface Implementation
// -----------------------------------------------------------------------------
class BF16ZClipCppCommHook
    : public c10d::CppCommHookInterface<std::shared_ptr<DDPBF16ZClipCppState>> {
 public:
  explicit BF16ZClipCppCommHook(std::shared_ptr<DDPBF16ZClipCppState> state)
      : c10d::CppCommHookInterface<std::shared_ptr<DDPBF16ZClipCppState>>(std::move(state)) {}

  ~BF16ZClipCppCommHook() override = default;

  c10::intrusive_ptr<c10::ivalue::Future> runHook(c10d::GradBucket& bucket) override {
    at::Tensor buf = bucket.getBuffer();
    const size_t b_idx = bucket.getIndex();
    const int64_t n_el = buf.numel();
    const int ws = state_->world_size;
    const float inv_ws = 1.0f / static_cast<float>(ws);

    const bool can_fast =
        buf.is_cuda() &&
        buf.scalar_type() == at::kFloat &&
        buf.is_contiguous() &&
        n_el > 0;

    at::Tensor compressed;
    const c10::DeviceIndex dev_idx = buf.is_cuda() ? buf.device().index() : -1;

    if (can_fast) {
      c10::cuda::CUDAGuard dev_guard(dev_idx);
      compressed = state_->get_bf16_scratch(b_idx, buf);
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();
      const int ctas = compute_grid_ctas(n_el);
      fp32_to_bf16_scale_kernel<<<ctas, kThreadsPerBlock, 0, stream>>>(
          buf.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(compressed.data_ptr<at::BFloat16>()),
          n_el,
          inv_ws);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      compressed = buf.to(at::kBFloat16);
      compressed.div_(static_cast<double>(ws));
      state_->fallback_required.store(true, std::memory_order_release);
    }

    std::vector<at::Tensor> tensors{compressed};
    c10d::AllreduceOptions opts;
    opts.reduceOp = c10d::ReduceOp::SUM;
    opts.asyncOp = true;
    auto work = state_->pg->allreduce(tensors, opts);
    auto fut = work->getFuture();

    // Capture `compressed` by value so persistent scratch stays alive until unpack launches.
    auto st = state_;
    using WeakStorage = c10::ivalue::Future::WeakStorage;
    return fut->then(
        [st, buf, compressed, b_idx, n_el, can_fast, dev_idx](
            c10::ivalue::Future& parent)
            -> std::tuple<c10::IValue, std::vector<WeakStorage>> {
          const c10::IValue& v = parent.value();
          at::Tensor val;
          if (v.isTensorList()) {
            val = v.toTensorList().get(0);
          } else if (v.isList()) {
            val = v.toList().get(0).toTensor();
          } else {
            val = v.toTensor();
          }

          const bool can_unpack =
              can_fast &&
              val.is_cuda() &&
              val.device() == buf.device() &&
              val.scalar_type() == at::kBFloat16 &&
              val.is_contiguous() &&
              val.numel() == n_el;

          const bool do_accum =
              can_unpack &&
              st->accum_norm_enabled &&
              st->bucket_sq_buf.defined() &&
              st->bucket_sq_buf.device() == buf.device();

          if (can_unpack) {
            c10::cuda::CUDAGuard dev_guard(dev_idx);
            cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();
            const int ctas = compute_grid_ctas(n_el);
            const auto* src_ptr =
                reinterpret_cast<const __nv_bfloat16*>(val.data_ptr<at::BFloat16>());
            float* dst_ptr = buf.data_ptr<float>();
            if (do_accum) {
              const int slot = (b_idx < static_cast<size_t>(kMaxBucketSlots))
                                   ? static_cast<int>(b_idx)
                                   : (kMaxBucketSlots - 1);
              float* slot_ptr = st->bucket_sq_buf.data_ptr<float>() + slot * kSlotStrideF32;
              bf16_unpack_norm_sq_kernel<true><<<ctas, kThreadsPerBlock, 0, stream>>>(
                  src_ptr, dst_ptr, slot_ptr, n_el);
              C10_CUDA_KERNEL_LAUNCH_CHECK();
              st->dirty_gpu_accum.store(true, std::memory_order_release);
              st->buckets_accumulated.fetch_add(1, std::memory_order_relaxed);
              st->accum_numel.fetch_add(n_el, std::memory_order_release);
            } else {
              bf16_unpack_norm_sq_kernel<false><<<ctas, kThreadsPerBlock, 0, stream>>>(
                  src_ptr, dst_ptr, nullptr, n_el);
              C10_CUDA_KERNEL_LAUNCH_CHECK();
              st->fallback_required.store(true, std::memory_order_release);
            }
          } else {
            buf.copy_(val);
            st->fallback_required.store(true, std::memory_order_release);
          }

          std::vector<WeakStorage> storages;
          storages.emplace_back(buf.storage().getWeakStorageImpl());
          return std::make_tuple(c10::IValue(buf), std::move(storages));
        },
        c10::TensorType::get());
  }
};

void register_bf16_zclip_cpp_hook(
    std::shared_ptr<c10d::Reducer> reducer,
    std::shared_ptr<DDPBF16ZClipCppState> state) {
  TORCH_CHECK(reducer != nullptr, "reducer must not be null");
  TORCH_CHECK(state != nullptr, "state must not be null");
  TORCH_CHECK(state->pg != nullptr, "state.pg must not be null");
  reducer->register_comm_hook(std::make_unique<BF16ZClipCppCommHook>(std::move(state)));
}

// Standalone microbenchmark helper exposing the exact C++ pack/unpack kernels directly.
void bench_pack_unpack_step(
    const at::Tensor& buf,
    const at::Tensor& scratch,
    const at::Tensor& bucket_sq_buf,
    int bucket_idx,
    float inv_world_size,
    bool accum_norm) {
  const int64_t n_el = buf.numel();
  const c10::DeviceIndex dev_idx = buf.device().index();
  c10::cuda::CUDAGuard dev_guard(dev_idx);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();
  const int ctas = compute_grid_ctas(n_el);
  fp32_to_bf16_scale_kernel<<<ctas, kThreadsPerBlock, 0, stream>>>(
      buf.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(scratch.data_ptr<at::BFloat16>()),
      n_el,
      inv_world_size);
  const int slot = (bucket_idx >= 0 && bucket_idx < kMaxBucketSlots)
                       ? bucket_idx
                       : (kMaxBucketSlots - 1);
  if (accum_norm) {
    float* slot_ptr = bucket_sq_buf.data_ptr<float>() + slot * kSlotStrideF32;
    bf16_unpack_norm_sq_kernel<true><<<ctas, kThreadsPerBlock, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scratch.data_ptr<at::BFloat16>()),
        buf.data_ptr<float>(),
        slot_ptr,
        n_el);
  } else {
    bf16_unpack_norm_sq_kernel<false><<<ctas, kThreadsPerBlock, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scratch.data_ptr<at::BFloat16>()),
        buf.data_ptr<float>(),
        nullptr,
        n_el);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace second_opt::vos

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace second_opt::vos;
  m.attr("MAX_BUCKET_SLOTS") = kMaxBucketSlots;
  m.attr("SLOT_STRIDE_F32") = kSlotStrideF32;

  py::class_<DDPBF16ZClipCppState, std::shared_ptr<DDPBF16ZClipCppState>>(
      m, "DDPBF16ZClipCppState")
      .def(py::init<
               c10::intrusive_ptr<c10d::ProcessGroup>,
               std::optional<at::Tensor>,
               int64_t,
               int>(),
           py::arg("process_group"),
           py::arg("bucket_sq_buf") = std::nullopt,
           py::arg("expected_trainable_numel") = 0,
           py::arg("world_size") = 0)
      .def("reset_step", &DDPBF16ZClipCppState::reset_step)
      .def("set_bucket_sq_buf", &DDPBF16ZClipCppState::set_bucket_sq_buf,
           py::arg("bucket_sq_buf") = std::nullopt)
      .def_property_readonly("buckets_accumulated",
          [](const DDPBF16ZClipCppState& s) {
            return s.buckets_accumulated.load(std::memory_order_acquire);
          })
      .def_property_readonly("accum_numel",
          [](const DDPBF16ZClipCppState& s) {
            return s.accum_numel.load(std::memory_order_acquire);
          })
      .def_property_readonly("fallback_required",
          [](const DDPBF16ZClipCppState& s) {
            return s.fallback_required.load(std::memory_order_acquire);
          })
      .def_property_readonly("expected_trainable_numel",
          [](const DDPBF16ZClipCppState& s) { return s.expected_trainable_numel; })
      .def_property(
          "_dirty_gpu_accum",
          [](const DDPBF16ZClipCppState& s) {
            return s.dirty_gpu_accum.load(std::memory_order_acquire);
          },
          [](DDPBF16ZClipCppState& s, bool v) {
            s.dirty_gpu_accum.store(v, std::memory_order_release);
          })
      .def_readonly("bucket_sq_buf", &DDPBF16ZClipCppState::bucket_sq_buf);

  m.def("register_bf16_zclip_cpp_hook", &register_bf16_zclip_cpp_hook,
        py::arg("reducer"), py::arg("state"));
  m.def("bench_pack_unpack_step", &bench_pack_unpack_step,
        py::arg("buf"), py::arg("scratch"), py::arg("bucket_sq_buf"),
        py::arg("bucket_idx"), py::arg("inv_world_size"), py::arg("accum_norm") = true);
}
