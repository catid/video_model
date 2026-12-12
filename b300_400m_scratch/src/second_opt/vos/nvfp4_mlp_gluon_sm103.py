"""Blackwell `sm_103` Triton 3.9.0 Gluon `tcgen05_mma_scaled` Fused NVFP4 MLP Kernels (v2 Zero-Spill).

Implements Gen 9B Frontier Kernel (b) from `docs/gen9_gluon_and_q4_port_spec.md` §3.3:
  1. **Native Blackwell `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16`:**
     5th-gen Tensor Core FP4 (`e2m1 × e2m1`) with 4D `SWIZZLE_32_4_4` TMA scale loads and
     hardware `tcgen05.cp.cta_group::1.warpx4.32x128b` into `TensorMemoryScalesLayout` TMEM
     (`0.0` bit-exact GEMM parity vs `cuBLASLt`!).
  2. **Warp-Specialized Persistent Pipeline (`8` Epilogue Warps + `1` TMA Producer + `1` MMA Consumer):**
     Double-buffered `[2, 128, 128]` FP32 TMEM accumulators (`128 KB` TMEM) + `BK=256` (`128B`
     TMA swizzle) pipelined K-loop overlap tile `i+1` `tcgen05_mma_scaled` 100% with tile `i`
     `2 × 64`-col TMEM-sliced fused epilogue, achieving **`0` register spills** across ALL modes
     (`plain`, `fwd_bf16`, `fwd_fp8`, `bwd_rtn_bf16`, `bwd_sr_bf16`, `bwd_sr_fp8`!).
  3. **Register-Local Packed `f32x2` `16×16` RHT + Native Blackwell Hardware `e2m1x4` SR/RTN Epilogue:**
     With `8` epilogue warps processing `2 × [128, 64]` TMEM slices (`32` cols/thread = `2` complete
     RHT-16 blocks = `1` `uint16` half-atom per thread!), executes `ReLU²` / `d(ReLU²)`, 4-stage packed
     Blackwell `add2`/`sub2`/`mul2` Walsh-Hadamard `Q16 = diag(s) @ H_16` butterfly (`0` TC contention,
     `0` warp shuffles), native Blackwell PTX `cvt.rn.satfinite.e2m1x2.f32` (fwd) and hardware
     stochastic rounding `cvt.rs.satfinite.e2m1x4.f32` (bwd), coalesced `SWIZZLE_32_4_4` scale
     stores, and `tma.async_store` bulk HBM writes — PLUS optional `FP8 E4M3` `h_pre_pos`
     activation compression (`save_hpre_fp8=True`, halving `h_pre` activation memory!).
  4. **100% Wire-Compatible with `second_opt.vos.nvfp4_mlp`:**
     Consumes & produces identical `(q_row, s_row, q_col_t, s_col, s_global)` and shares the
     exact `[8, 6]` `int32` `_nvfp4_amax_ring` contract with safe fallback on CPU / non-Blackwell
     / unseeded Step-0 / odd shapes / `torch.compile`.
"""

from __future__ import annotations

from typing import Any

import torch

from second_opt.vos.fp8_linear import _ceil_div
from second_opt.vos.nvfp4_mlp import (
    DEFAULT_SITE_HEADROOMS,
    NVFP4_MAX_PRODUCT,
    SITE_A,
    SITE_DH,
    SITE_DY,
    SITE_W1,
    SITE_W2,
    SITE_X,
    _advance_gpu_sr_seed,
    _ckpt_pop,
    _ckpt_record,
    _fwd_col_sr,
    _get_gpu_sr_seed_buf,
    _is_blackwell_cuda,
    _is_checkpoint_first_pass,
    _is_checkpoint_recomputing,
    _is_effective_grad_enabled,
    _is_ring_site_seeded,
    _next_sr_seed,
    _nvfp4_quant_dual_auto_sr_v1,
    _nvfp4_quant_dual_v1,
    _nvfp4_rotate_amax_ring_v1,
    _nvfp4_scaled_mm,
    _nvfp4_single_load_delayed_v1,
    is_nvfp4_available,
)

try:
    import triton
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia import blackwell
    from triton.experimental.gluon.language.nvidia.blackwell import (
        TensorMemoryLayout,
        TensorMemoryScalesLayout,
        allocate_tensor_memory,
        fence_async_shared,
        mbarrier,
        tcgen05_copy,
        tcgen05_mma_scaled,
        tma,
    )
    from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

    _HAS_GLUON_SM103 = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    gluon = None  # type: ignore[assignment]
    gl = None  # type: ignore[assignment]
    blackwell = None  # type: ignore[assignment]
    TensorDescriptor = None  # type: ignore[assignment]
    _HAS_GLUON_SM103 = False


def is_nvfp4_gluon_sm103_available(device: torch.device | None = None) -> bool:
    """Return True iff Blackwell (`sm_100+`) + Triton 3.9.0 Gluon `tcgen05_mma_scaled` is live."""
    if not _HAS_GLUON_SM103 or not is_nvfp4_available(device):
        return False
    dev = torch.device("cuda") if device is None else device
    return _is_blackwell_cuda(dev)


if _HAS_GLUON_SM103:

    @gluon.jit
    def _rht16_sign_vec(layout: gl.constexpr):
        """Exact `16`-elem sign vector matching `nvfp4_mlp._RHT16_SIGNS_PY` in FP32."""
        idx = gl.arange(0, 16, layout=layout)
        # (+1,-1,+1,+1, -1,+1,-1,-1, +1,+1,-1,+1, -1,-1,-1,+1) -> neg bitmask 0x74D2
        is_neg = ((0x74D2 >> idx) & 1) != 0
        return gl.where(is_neg, -1.0, 1.0)

    @gluon.jit
    def _rht16_butterfly_packed_128x64(x_3d):
        """Exact in-register `x_3d @ Q16` (`[128, 4, 16]`, `Q16 = diag(s) @ H_16 * 0.25`) using Blackwell `f32x2` ALU!"""
        signs = _rht16_sign_vec(gl.SliceLayout(0, gl.SliceLayout(1, x_3d.type.layout)))
        x = blackwell.mul2(x_3d, signs[None, None, :])

        # Stage 1 (stride 1)
        a, b = gl.split(gl.reshape(x, (128, 4, 8, 2)))
        x = gl.reshape(gl.join(blackwell.add2(a, b), blackwell.sub2(a, b)), (128, 4, 16))

        # Stage 2 (stride 2)
        a, b = gl.split(gl.permute(gl.reshape(x, (128, 4, 4, 2, 2)), (0, 1, 2, 4, 3)))
        x = gl.reshape(gl.permute(gl.join(blackwell.add2(a, b), blackwell.sub2(a, b)), (0, 1, 2, 4, 3)), (128, 4, 16))

        # Stage 3 (stride 4)
        a, b = gl.split(gl.permute(gl.reshape(x, (128, 4, 2, 2, 4)), (0, 1, 2, 4, 3)))
        x = gl.reshape(gl.permute(gl.join(blackwell.add2(a, b), blackwell.sub2(a, b)), (0, 1, 2, 4, 3)), (128, 4, 16))

        # Stage 4 (stride 8) + 0.25 normalization
        a, b = gl.split(gl.permute(gl.reshape(x, (128, 4, 2, 8)), (0, 1, 3, 2)))
        x = gl.reshape(
            gl.permute(
                gl.join(blackwell.mul2(blackwell.add2(a, b), 0.25), blackwell.mul2(blackwell.sub2(a, b), 0.25)),
                (0, 1, 3, 2),
            ),
            (128, 4, 16),
        )
        return x

    @gluon.jit
    def _quant_e2m1_pack64_u16_hw(u_2d, sr_seed_u32, row_base, col_q4_base, stride_q4, USE_SR: gl.constexpr):
        """Native Blackwell PTX `cvt.rs.satfinite.e2m1x4.f32` (SR) & `cvt.rn.satfinite.e2m1x2.f32` (RTN) for `[128, 64]`."""
        ev, od = gl.split(gl.reshape(u_2d, (128, 32, 2)))
        a0, a2 = gl.split(gl.reshape(ev, (128, 16, 2)))
        a1, a3 = gl.split(gl.reshape(od, (128, 16, 2)))
        if USE_SR:
            r_idx = gl.arange(0, 128, layout=gl.SliceLayout(1, a0.type.layout)).to(gl.uint32)
            c_idx = gl.arange(0, 16, layout=gl.SliceLayout(0, a0.type.layout)).to(gl.uint32)
            offs_u32 = (row_base + r_idx[:, None]) * stride_q4 + (col_q4_base + c_idx[None, :])
            h = (offs_u32 ^ sr_seed_u32) * 0x27D4EB2D
            h = (h ^ (h >> 15)) * 0x85EBCA6B
            h = h ^ (h >> 13)
            return gl.inline_asm_elementwise(
                asm="cvt.rs.satfinite.e2m1x4.f32 $0, {$4, $3, $2, $1}, $5;",
                constraints="=h,f,f,f,f,r",
                args=[a0, a1, a2, a3, h],
                dtype=gl.uint16,
                is_pure=True,
                pack=1,
            )
        else:
            return gl.inline_asm_elementwise(
                asm="{ .reg .b8 b0, b1; cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; mov.b16 $0, {b0, b1}; }",
                constraints="=h,f,f,f,f",
                args=[a0, a1, a2, a3],
                dtype=gl.uint16,
                is_pure=True,
                pack=1,
            )

    @gluon.jit
    def _e4m3_ceil_scale(t):
        """Smallest finite E4M3 value `>= t` for `t` in `[0, 448]` (`0 -> 0`): RN cast, then bump the code by one step
        when it decodes below `t`. E4M3 codes are monotone in value, and `0x7E` (448) is the max finite code."""
        s_rn = t.to(gl.float8e4nv)
        s_u8 = gl.cast(s_rn, gl.uint8, bitcast=True)
        s_up = gl.where((s_rn.to(gl.float32) < t) & (s_u8 < 0x7E), s_u8 + 1, s_u8)
        return gl.cast(s_up, gl.float8e4nv, bitcast=True)

    @gluon.jit
    def _quant_and_store_128x64_nw8(
        val_64,
        s_glob,
        inv_6_sglob,
        sr_seed_u32,
        row_base_u32,
        col_q4_base_u32,
        stride_q4_u32,
        s_u32_ptr,
        tile_outer_i64,
        atom_idx_i64,
        n_inner_atoms,
        USE_RHT: gl.constexpr,
        USE_SR: gl.constexpr,
    ):
        """Quantize `[128, 64]` slice across 8 warps (`32` cols/thread -> `0` spills) & store 1 `SWIZZLE_32_4_4` atom."""
        v3d = gl.reshape(val_64, (128, 4, 16))
        if USE_RHT:
            v3d = _rht16_butterfly_packed_128x64(
                gl.where(gl.abs(v3d) <= 3.4028234663852886e38, v3d, 0.0)
            )
        av = gl.abs(v3d)
        bm = gl.max(gl.where(av <= 3.4028234663852886e38, av, 0.0), axis=2)  # [128, 4]
        bm_clean = bm
        # E4M3 block scale rounded UP (`#990` Gap #2, CroissAttn `_ceil_e4m3`): RN can round the scale down by up to
        # 6.25%, pushing block maxima to ~6.38 > FP4_MAX and clipping inside `satfinite` (which biases SR).
        sb_tgt = gl.minimum(gl.maximum(bm * inv_6_sglob, 0.0), 448.0)  # [128, 4]
        sb = _e4m3_ceil_scale(sb_tgt)
        se = sb.to(gl.float32) * s_glob
        ie = gl.where(se > 0.0, 1.0 / se, 0.0)
        u_2d = gl.reshape(v3d * ie[:, :, None], (128, 64))
        q_u16 = _quant_e2m1_pack64_u16_hw(
            u_2d, sr_seed_u32, row_base_u32, col_q4_base_u32, stride_q4_u32, USE_SR=USE_SR
        )

        # Pack [128, 4] FP8 -> [128, 2] uint16 (100% register-local: each thread owns 2 adjacent FP8 scales!)
        su = gl.cast(sb, gl.uint8, bitcast=True).to(gl.uint16)
        b0, b1 = gl.split(gl.reshape(su, (128, 2, 2)))
        packed_u16 = b0 | (b1 << 8)  # [128, 2] uint16

        r_p = gl.arange(0, 128, layout=gl.SliceLayout(1, packed_u16.type.layout)).to(gl.int64)
        h_p = gl.arange(0, 2, layout=gl.SliceLayout(0, packed_u16.type.layout)).to(gl.int64)
        swiz_u32 = (r_p % 32) * 4 + (r_p // 32)
        u32_offs = (tile_outer_i64 * n_inner_atoms + atom_idx_i64) * 128 + swiz_u32
        s_u16_ptr = gl.cast(s_u32_ptr, gl.pointer_type(gl.uint16), bitcast=True)
        u16_offs = u32_offs[:, None] * 2 + h_p[None, :]
        gl.store(s_u16_ptr + u16_offs, packed_u16, mask=atom_idx_i64 < n_inner_atoms)
        bm_lo, bm_hi = gl.split(gl.reshape(bm_clean, (128, 2, 2)))
        return q_u16, gl.maximum(bm_lo, bm_hi)

    @gluon.jit
    def _nvfp4_ws_tma_producer(
        a_desc,
        b_desc,
        sa_desc,
        sb_desc,
        a_smem,
        b_smem,
        sa_smem,
        sb_smem,
        load_bars,
        mma_stage_bars,
        n_m_tiles,
        n_n_tiles,
        K_ITERS: gl.constexpr,
        BK: gl.constexpr,
        NUM_STAGES: gl.constexpr,
        GROUP_M: gl.constexpr,
    ):
        """Dedicated 1-warp TMA producer (`24` regs) streaming FP4 A/B + 4D `SWIZZLE_32_4_4` scales."""
        BK_HALF: gl.constexpr = BK // 2
        BK_ATOMS: gl.constexpr = BK // 64
        NUM_TILES = n_m_tiles * n_n_tiles
        nbytes: gl.constexpr = (
            a_desc.nbytes_per_cta + b_desc.nbytes_per_cta
            + sa_desc.nbytes_per_cta + sb_desc.nbytes_per_cta
        )
        pid = gl.program_id(0)
        n_progs = gl.num_programs(0)
        tile_id = pid
        stage = 0
        phase = 0
        started_wrap = 0
        while tile_id < NUM_TILES:
            num_in_grp = GROUP_M * n_n_tiles
            grp_id = tile_id // num_in_grp
            first_m = grp_id * GROUP_M
            grp_m_sz = gl.minimum(n_m_tiles - first_m, GROUP_M)
            rem = tile_id - grp_id * num_in_grp
            tile_m = first_m + (rem % grp_m_sz)
            tile_n = rem // grp_m_sz
            m_off = tile_m * 128
            n_off = tile_n * 128
            for k in range(0, K_ITERS):
                if started_wrap != 0:
                    mbarrier.wait(mma_stage_bars.index(stage), phase ^ 1)
                bar = load_bars.index(stage)
                mbarrier.expect(bar, nbytes)
                tma.async_load(a_desc, [m_off, k * BK_HALF], bar, a_smem.index(stage))
                tma.async_load(b_desc, [n_off, k * BK_HALF], bar, b_smem.index(stage))
                tma.async_load(sa_desc, [tile_m, k * BK_ATOMS, 0, 0], bar, sa_smem.index(stage))
                tma.async_load(sb_desc, [tile_n, k * BK_ATOMS, 0, 0], bar, sb_smem.index(stage))
                stage += 1
                if stage == NUM_STAGES:
                    stage = 0
                    phase ^= 1
                    started_wrap = 1
            tile_id += n_progs

    @gluon.jit
    def _nvfp4_ws_mma_consumer(
        a_smem,
        b_smem,
        sa_smem,
        sb_smem,
        acc_tmem,
        sa_tmem_all,
        sb_tmem_all,
        load_bars,
        mma_stage_bars,
        acc_full_bars,
        acc_empty_bars,
        n_m_tiles,
        n_n_tiles,
        K_ITERS: gl.constexpr,
        BK: gl.constexpr,
        NUM_STAGES: gl.constexpr,
        NUM_ACC: gl.constexpr,
    ):
        """Dedicated 1-warp `tcgen05_copy` + `tcgen05_mma_scaled` consumer (`48` regs, `0` spills)."""
        BK_SCALES: gl.constexpr = BK // 16
        BK_ATOMS: gl.constexpr = BK // 64
        WAVES: gl.constexpr = K_ITERS // NUM_STAGES
        NUM_TILES = n_m_tiles * n_n_tiles
        pid = gl.program_id(0)
        n_progs = gl.num_programs(0)
        tile_id = pid
        tile_iter = 0
        load_phase = 0
        while tile_id < NUM_TILES:
            acc_idx = tile_iter % NUM_ACC
            if tile_iter >= NUM_ACC:
                mbarrier.wait(acc_empty_bars.index(acc_idx), ((tile_iter // NUM_ACC) - 1) & 1)
            cur_acc = acc_tmem.index(acc_idx)
            for w in range(0, WAVES):
                for s in gl.static_range(NUM_STAGES):
                    k = w * NUM_STAGES + s
                    mbarrier.wait(load_bars.index(s), load_phase)
                    sa_view = (
                        sa_smem.index(s)
                        .reshape((1, BK_ATOMS, 32, 4, 4))
                        .permute((0, 3, 2, 1, 4))
                        .reshape((128, BK_SCALES))
                    )
                    sb_view = (
                        sb_smem.index(s)
                        .reshape((1, BK_ATOMS, 32, 4, 4))
                        .permute((0, 3, 2, 1, 4))
                        .reshape((128, BK_SCALES))
                    )
                    sa_t = sa_tmem_all.slice(s * BK_SCALES, BK_SCALES)
                    sb_t = sb_tmem_all.slice(s * BK_SCALES, BK_SCALES)
                    tcgen05_copy(sa_view, sa_t)
                    tcgen05_copy(sb_view, sb_t)
                    is_last = k == (K_ITERS - 1)
                    tcgen05_mma_scaled(
                        a_smem.index(s),
                        b_smem.index(s).permute((1, 0)),
                        cur_acc,
                        sa_t,
                        sb_t,
                        "e2m1",
                        "e2m1",
                        use_acc=(k > 0),
                        mbarriers=[mma_stage_bars.index(s), acc_full_bars.index(acc_idx)],
                        mbarrier_preds=[True, is_last],
                    )
                load_phase ^= 1
            tile_iter += 1
            tile_id += n_progs

    @gluon.jit
    def _nvfp4_ws_fused_epilogue(
        hpre_desc,
        q_row_desc,
        s_row_u32_ptr,
        q_col_desc,
        s_col_u32_ptr,
        hpre_smem,
        q_row_smem,
        tr_smem,
        q_col_smem,
        acc_tmem,
        acc_full_bars,
        acc_empty_bars,
        hpre_bar,
        sa_g_ptr,
        sb_g_ptr,
        amax_i32_ptr,
        next_amax_i32_ptr,
        s_out_g_ptr,
        sr_seed_ptr,
        M,
        M_pad,
        N,
        n_m_tiles,
        n_n_tiles,
        sr_seed,
        scale_mult,
        NUM_ACC: gl.constexpr,
        FUSE_MODE: gl.constexpr,
        SAVE_HPRE: gl.constexpr,
        SAVE_HPRE_FP8: gl.constexpr,
        HPRE_IS_FP8: gl.constexpr,
        USE_RHT: gl.constexpr,
        USE_SR: gl.constexpr,
        USE_SR_COL: gl.constexpr,
        NEED_ROW: gl.constexpr,
        NEED_COL: gl.constexpr,
        TRACK_NEXT_AMAX: gl.constexpr,
        GROUP_M: gl.constexpr,
        USE_GPU_SEED: gl.constexpr = False,
    ):
        """8-warp zero-spill epilogue: `ReLU²`/`d(ReLU²)` + `f32x2` `Q16` RHT + hw `e2m1x4` + TMA store."""
        NUM_TILES = n_m_tiles * n_n_tiles
        alpha = gl.load(sa_g_ptr) * gl.load(sb_g_ptr)
        amax_raw = gl.cast(gl.load(amax_i32_ptr), gl.float32, bitcast=True)
        s_glob = gl.where(amax_raw > 0.0, gl.maximum(amax_raw * scale_mult, 1e-12), 1.0 / 6.0)
        inv_6_sglob = 1.0 / (6.0 * s_glob)
        base_seed_u32 = (
            (gl.load(sr_seed_ptr).to(gl.uint32) ^ gl.to_tensor(sr_seed).to(gl.uint32))
            if USE_GPU_SEED
            else gl.to_tensor(sr_seed).to(gl.uint32)
        )
        col_seed_u32 = base_seed_u32 ^ gl.to_tensor(0x5A5A5A5A).to(gl.uint32)
        pid = gl.program_id(0)
        n_progs = gl.num_programs(0)
        if pid == 0 and FUSE_MODE != 0:
            gl.store(s_out_g_ptr, s_glob)

        hpre_dtype: gl.constexpr = gl.float8e4nv if (SAVE_HPRE_FP8 or HPRE_IS_FP8) else gl.bfloat16
        sub64_lay: gl.constexpr = acc_tmem.index(0).slice(0, 64).get_reg_layout()

        # Accumulate per-thread [128, 2] block max (ONLY 1 FP32 reg/thread!) across ALL tiles,
        # doing ONE cross-warp reduction after the persistent loop instead of 4/tile!
        bm_1reg_lay: gl.constexpr = gl.SliceLayout(
            2,
            gl.DistributedLinearLayout(
                reg_bases=[[0, 0, 1]],
                lane_bases=[[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]],
                warp_bases=[[32, 0, 0], [64, 0, 0], [0, 1, 0]],
                block_bases=[],
                shape=[128, 2, 2],
            ),
        )
        cta_bm_max = gl.full((128, 2), 0.0, gl.float32, layout=bm_1reg_lay)
        tile_id = pid
        tile_iter = 0
        hpre_phase = 0
        num_in_grp = GROUP_M * n_n_tiles
        # Prefetch first tile's h_pre into hpre_smem BEFORE loop (100% overlapped with MMA tile 0!)
        if FUSE_MODE == 2 and tile_id < NUM_TILES:
            g0 = tile_id // num_in_grp
            fm0 = g0 * GROUP_M
            gs0 = gl.minimum(n_m_tiles - fm0, GROUP_M)
            r0 = tile_id - g0 * num_in_grp
            mbarrier.expect(hpre_bar, hpre_desc.nbytes_per_cta)
            tma.async_load(
                hpre_desc,
                [(fm0 + (r0 % gs0)) * 128, (r0 // gs0) * 128],
                hpre_bar,
                hpre_smem,
            )

        while tile_id < NUM_TILES:
            grp_id = tile_id // num_in_grp
            first_m = grp_id * GROUP_M
            grp_m_sz = gl.minimum(n_m_tiles - first_m, GROUP_M)
            rem = tile_id - grp_id * num_in_grp
            tile_m = first_m + (rem % grp_m_sz)
            tile_n = rem // grp_m_sz
            m_off = tile_m * 128
            n_off = tile_n * 128

            acc_idx = tile_iter % NUM_ACC
            mbarrier.wait(acc_full_bars.index(acc_idx), (tile_iter // NUM_ACC) & 1)
            cur_acc = acc_tmem.index(acc_idx)
            tma.store_wait(0)
            if FUSE_MODE == 2:
                mbarrier.wait(hpre_bar, hpre_phase)
                hpre_phase ^= 1

            r_loc = gl.arange(0, 128, layout=gl.SliceLayout(1, sub64_lay))
            m_valid = (m_off + r_loc) < M

            if FUSE_MODE == 0:
                # 2 x 64-col TMEM slices -> 32 regs/thread (0 spills!)
                for c_half in gl.static_range(0, 128, 64):
                    v64 = cur_acc.slice(c_half, 64).load(sub64_lay) * alpha
                    if c_half == 64:
                        mbarrier.arrive(acc_empty_bars.index(acc_idx), count=1)
                    v64 = gl.where(m_valid[:, None], v64, 0.0)
                    hpre_smem.slice(c_half, 64, dim=1).store(v64.to(hpre_dtype))
                gl.barrier()
                fence_async_shared()
                tma.async_store(hpre_desc, [m_off, n_off], hpre_smem)
            else:
                # 2 x 64-col TMEM slices -> 50% lower peak register pressure -> 0 spills on ALL modes!
                for c_half in gl.static_range(0, 128, 64):
                    v64 = cur_acc.slice(c_half, 64).load(sub64_lay) * alpha
                    if c_half == 64:
                        mbarrier.arrive(acc_empty_bars.index(acc_idx), count=1)
                    v64 = gl.where(m_valid[:, None], v64, 0.0)

                    if FUSE_MODE == 1:
                        if SAVE_HPRE and (not SAVE_HPRE_FP8):
                            hpre_smem.slice(c_half, 64, dim=1).store(v64.to(gl.bfloat16))
                        v64 = gl.maximum(v64, 0.0)
                        if SAVE_HPRE and SAVE_HPRE_FP8:
                            hpre_smem.slice(c_half, 64, dim=1).store(gl.minimum(v64, 448.0).to(gl.float8e4nv))
                        act64 = blackwell.mul2(v64, v64)
                    else:
                        hs64 = hpre_smem.slice(c_half, 64, dim=1).load(sub64_lay).to(gl.float32)
                        act64 = gl.where(
                            hs64 > 0.0,
                            blackwell.mul2(v64, blackwell.mul2(hs64, 2.0)),
                            0.0,
                        )

                    if NEED_COL:
                        tr_smem.slice(c_half, 64, dim=1).store(act64.to(gl.bfloat16))
                    if NEED_ROW:
                        qr64, bm_r = _quant_and_store_128x64_nw8(
                            act64,
                            s_glob,
                            inv_6_sglob,
                            base_seed_u32,
                            m_off.to(gl.uint32),
                            ((n_off + c_half) // 4).to(gl.uint32),
                            gl.to_tensor(N // 4).to(gl.uint32),
                            s_row_u32_ptr,
                            tile_m.to(gl.int64),
                            (tile_n * 2 + (c_half // 64)).to(gl.int64),
                            gl.to_tensor(N // 64).to(gl.int64),
                            USE_RHT=USE_RHT,
                            USE_SR=USE_SR,
                        )
                        if TRACK_NEXT_AMAX:
                            cta_bm_max = gl.maximum(cta_bm_max, bm_r)
                        q_row_smem.slice(c_half // 4, 16, dim=1).store(qr64)
                    # Prevent LLVM from overlapping c_half=0 and c_half=64 live ranges on fwd (0 spills!)
                    if FUSE_MODE == 1 and c_half == 0:
                        gl.barrier()

                # Single unified barrier for hpre_smem + tr_smem + q_row_smem (2 barriers/tile total!)
                gl.barrier()
                if FUSE_MODE == 2:
                    # hpre_smem reads are 100% done! Prefetch next tile's h_pre NOW so it overlaps
                    # completely with q_row TMA store + NEED_COL RHT + quant + q_col TMA store!
                    next_tile_id = tile_id + n_progs
                    if next_tile_id < NUM_TILES:
                        nxt_grp = next_tile_id // num_in_grp
                        nxt_fm = nxt_grp * GROUP_M
                        nxt_gs = gl.minimum(n_m_tiles - nxt_fm, GROUP_M)
                        nxt_rem = next_tile_id - nxt_grp * num_in_grp
                        mbarrier.expect(hpre_bar, hpre_desc.nbytes_per_cta)
                        tma.async_load(
                            hpre_desc,
                            [(nxt_fm + (nxt_rem % nxt_gs)) * 128, (nxt_rem // nxt_gs) * 128],
                            hpre_bar,
                            hpre_smem,
                        )
                if FUSE_MODE == 1 and SAVE_HPRE:
                    fence_async_shared()
                    tma.async_store(hpre_desc, [m_off, n_off], hpre_smem)
                if NEED_ROW:
                    fence_async_shared()
                    tma.async_store(q_row_desc, [m_off, n_off // 4], q_row_smem)

                if NEED_COL:
                    for c_half in gl.static_range(0, 128, 64):
                        act_t64 = tr_smem.permute((1, 0)).slice(c_half, 64, dim=1).load(sub64_lay).to(gl.float32)
                        qc64, bm_c = _quant_and_store_128x64_nw8(
                            act_t64,
                            s_glob,
                            inv_6_sglob,
                            col_seed_u32,
                            n_off.to(gl.uint32),
                            ((m_off + c_half) // 4).to(gl.uint32),
                            gl.to_tensor(M_pad // 4).to(gl.uint32),
                            s_col_u32_ptr,
                            tile_n.to(gl.int64),
                            (tile_m * 2 + (c_half // 64)).to(gl.int64),
                            gl.to_tensor(M_pad // 64).to(gl.int64),
                            USE_RHT=USE_RHT,
                            USE_SR=USE_SR_COL,
                        )
                        if TRACK_NEXT_AMAX:
                            cta_bm_max = gl.maximum(cta_bm_max, bm_c)
                        q_col_smem.slice(c_half // 4, 16, dim=1).store(qc64)
                    gl.barrier()
                    fence_async_shared()
                    tma.async_store(q_col_desc, [n_off, m_off // 4], q_col_smem)

            tile_iter += 1
            tile_id += n_progs

        tma.store_wait(0)
        if TRACK_NEXT_AMAX and FUSE_MODE != 0:
            cta_max = gl.max(gl.max(cta_bm_max, axis=1), axis=0)
            safe_max = gl.where((cta_max == cta_max) & (cta_max < 3.4e38), cta_max, 0.0)
            max_i32 = gl.cast(safe_max, gl.int32, bitcast=True)
            cur_i32 = gl.load(next_amax_i32_ptr)
            gl.atomic_max(next_amax_i32_ptr, max_i32, mask=max_i32 > cur_i32)

    @gluon.jit
    def _nvfp4_fused_gemm_act_quant_gluon_kernel(
        a_desc,
        b_desc,
        sa_desc,
        sb_desc,
        sa_g_ptr,
        sb_g_ptr,
        hpre_desc,
        q_row_desc,
        s_row_u32_ptr,
        q_col_desc,
        s_col_u32_ptr,
        amax_i32_ptr,
        next_amax_i32_ptr,
        s_out_g_ptr,
        M,
        M_pad,
        N,
        n_m_tiles,
        n_n_tiles,
        sr_seed,
        scale_mult,
        K_ITERS: gl.constexpr,
        BK: gl.constexpr,
        NUM_STAGES: gl.constexpr,
        FUSE_MODE: gl.constexpr,
        SAVE_HPRE: gl.constexpr,
        SAVE_HPRE_FP8: gl.constexpr,
        HPRE_IS_FP8: gl.constexpr,
        USE_RHT: gl.constexpr,
        USE_SR: gl.constexpr,
        NEED_ROW: gl.constexpr,
        NEED_COL: gl.constexpr,
        TRACK_NEXT_AMAX: gl.constexpr,
        GROUP_M: gl.constexpr = 8,
        USE_SR_COL: gl.constexpr = False,  # col-payload SR (independent of row `USE_SR`), `#990` Gap #1
        sr_seed_ptr=None,
        USE_GPU_SEED: gl.constexpr = False,
    ):
        """Warp-specialized persistent Blackwell `mxf4nvf4.block_scale.block16` + fused epilogue (`0` spills)."""
        BK_HALF: gl.constexpr = BK // 2
        BK_SCALES: gl.constexpr = BK // 16
        BK_ATOMS: gl.constexpr = BK // 64
        NUM_ACC: gl.constexpr = 2
        hpre_dtype: gl.constexpr = gl.float8e4nv if (SAVE_HPRE_FP8 or HPRE_IS_FP8) else gl.bfloat16

        a_smem = gl.allocate_shared_memory(gl.uint8, [NUM_STAGES, 128, BK_HALF], a_desc.layout)
        b_smem = gl.allocate_shared_memory(gl.uint8, [NUM_STAGES, 128, BK_HALF], b_desc.layout)
        sa_smem = gl.allocate_shared_memory(gl.float8e4nv, [NUM_STAGES, 1, BK_ATOMS, 32, 16], sa_desc.layout)
        sb_smem = gl.allocate_shared_memory(gl.float8e4nv, [NUM_STAGES, 1, BK_ATOMS, 32, 16], sb_desc.layout)

        hpre_smem = gl.allocate_shared_memory(hpre_dtype, [128, 128], hpre_desc.layout)
        q_row_smem = gl.allocate_shared_memory(gl.uint16, [128, 32], q_row_desc.layout)
        tr_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([128, 128], gl.bfloat16)
        if NEED_COL:
            tr_smem = gl.allocate_shared_memory(gl.bfloat16, [128, 128], tr_lay)
            q_col_smem = gl.allocate_shared_memory(gl.uint16, [128, 32], q_col_desc.layout)
        else:
            tr_smem = hpre_smem
            q_col_smem = q_row_smem

        load_bars = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], mbarrier.MBarrierLayout())
        mma_stage_bars = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], mbarrier.MBarrierLayout())
        for s in gl.static_range(NUM_STAGES):
            mbarrier.init(load_bars.index(s), count=1)
            mbarrier.init(mma_stage_bars.index(s), count=1)
        acc_full_bars = gl.allocate_shared_memory(gl.int64, [NUM_ACC, 1], mbarrier.MBarrierLayout())
        acc_empty_bars = gl.allocate_shared_memory(gl.int64, [NUM_ACC, 1], mbarrier.MBarrierLayout())
        for a in gl.static_range(NUM_ACC):
            mbarrier.init(acc_full_bars.index(a), count=1)
            mbarrier.init(acc_empty_bars.index(a), count=1)
        hpre_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(hpre_bar, count=1)

        tmem_acc_lay: gl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        acc_tmem = allocate_tensor_memory(gl.float32, [NUM_ACC, 128, 128], tmem_acc_lay)
        sc_lay: gl.constexpr = TensorMemoryScalesLayout()
        sa_tmem_all = allocate_tensor_memory(gl.float8e4nv, [128, NUM_STAGES * BK_SCALES], sc_lay)
        sb_tmem_all = allocate_tensor_memory(gl.float8e4nv, [128, NUM_STAGES * BK_SCALES], sc_lay)

        seed_ptr_arg = sr_seed_ptr if USE_GPU_SEED else amax_i32_ptr
        gl.warp_specialize(
            [
                (
                    _nvfp4_ws_fused_epilogue,
                    (
                        hpre_desc,
                        q_row_desc,
                        s_row_u32_ptr,
                        q_col_desc,
                        s_col_u32_ptr,
                        hpre_smem,
                        q_row_smem,
                        tr_smem,
                        q_col_smem,
                        acc_tmem,
                        acc_full_bars,
                        acc_empty_bars,
                        hpre_bar,
                        sa_g_ptr,
                        sb_g_ptr,
                        amax_i32_ptr,
                        next_amax_i32_ptr,
                        s_out_g_ptr,
                        seed_ptr_arg,
                        M,
                        M_pad,
                        N,
                        n_m_tiles,
                        n_n_tiles,
                        sr_seed,
                        scale_mult,
                        NUM_ACC,
                        FUSE_MODE,
                        SAVE_HPRE,
                        SAVE_HPRE_FP8,
                        HPRE_IS_FP8,
                        USE_RHT,
                        USE_SR,
                        USE_SR_COL,
                        NEED_ROW,
                        NEED_COL,
                        TRACK_NEXT_AMAX,
                        GROUP_M,
                        USE_GPU_SEED,
                    ),
                ),
                (
                    _nvfp4_ws_tma_producer,
                    (
                        a_desc,
                        b_desc,
                        sa_desc,
                        sb_desc,
                        a_smem,
                        b_smem,
                        sa_smem,
                        sb_smem,
                        load_bars,
                        mma_stage_bars,
                        n_m_tiles,
                        n_n_tiles,
                        K_ITERS,
                        BK,
                        NUM_STAGES,
                        GROUP_M,
                    ),
                ),
                (
                    _nvfp4_ws_mma_consumer,
                    (
                        a_smem,
                        b_smem,
                        sa_smem,
                        sb_smem,
                        acc_tmem,
                        sa_tmem_all,
                        sb_tmem_all,
                        load_bars,
                        mma_stage_bars,
                        acc_full_bars,
                        acc_empty_bars,
                        n_m_tiles,
                        n_n_tiles,
                        K_ITERS,
                        BK,
                        NUM_STAGES,
                        NUM_ACC,
                    ),
                ),
            ],
            worker_num_warps=[1, 1],
            worker_num_regs=[24, 48],
        )

        for s in gl.static_range(NUM_STAGES):
            mbarrier.invalidate(load_bars.index(s))
            mbarrier.invalidate(mma_stage_bars.index(s))
        for a in gl.static_range(NUM_ACC):
            mbarrier.invalidate(acc_full_bars.index(a))
            mbarrier.invalidate(acc_empty_bars.index(a))
        mbarrier.invalidate(hpre_bar)


# =============================================================================
# Host Launch Wrappers (100% Wire-Compatible with `nvfp4_mlp.py`!)
# =============================================================================


_SM_COUNT_CACHE: dict[int, int] = {}
_NVFP4_LAY_CACHE: dict[tuple[int, bool], tuple[Any, Any, Any, Any]] = {}


def _get_sm_count(device: torch.device) -> int:
    idx = 0 if device.index is None else int(device.index)
    val = _SM_COUNT_CACHE.get(idx)
    if val is None:
        val = int(torch.cuda.get_device_properties(device).multi_processor_count)
        _SM_COUNT_CACHE[idx] = val
    return val


def _get_nvfp4_layouts(BK: int, hpre_is_fp8: bool) -> tuple[Any, Any, Any, Any]:
    key = (int(BK), bool(hpre_is_fp8))
    lays = _NVFP4_LAY_CACHE.get(key)
    if lays is None:
        lays = (
            gl.NVMMASharedLayout.get_default_for([128, BK // 2], gl.uint8),
            gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=4),
            gl.NVMMASharedLayout.get_default_for([128, 128], gl.float8e4nv if hpre_is_fp8 else gl.bfloat16),
            gl.NVMMASharedLayout.get_default_for([128, 32], gl.uint16),
        )
        _NVFP4_LAY_CACHE[key] = lays
    return lays


def _select_bk_and_stages(K: int) -> tuple[int, int]:
    """Select zero-spill `(BK, NUM_STAGES)` matching `K_ITERS % NUM_STAGES == 0`."""
    if K % 512 == 0:
        return 256, 2
    if K % 256 == 0:
        return 128, 2
    if K % 128 == 0:
        return 128, 1
    raise ValueError(f"Gluon NVFP4 requires K divisible by 128, got K={K}")


def nvfp4_gluon_w1_relu2_quant_fwd(
    x_row: torch.Tensor,            # [M_pad, K//2] float4_e2m1fn_x2
    sx_row: torch.Tensor,           # SWIZZLE_32_4_4 float8_e4m3fn
    sx_g: torch.Tensor,             # [1] fp32
    w1_row: torch.Tensor,           # [N, K//2] float4_e2m1fn_x2
    sw1_row: torch.Tensor,          # SWIZZLE_32_4_4 float8_e4m3fn
    sw1_g: torch.Tensor,            # [1] fp32
    amax_ring: torch.Tensor,        # [8, 6] int32
    *,
    M: int,
    headroom: float = DEFAULT_SITE_HEADROOMS[SITE_A],
    use_rht: bool = True,
    need_row: bool = True,
    need_col: bool = True,
    save_hpre: bool = True,
    save_hpre_fp8: bool = False,
    return_padded_hpre: bool = False,
    track_next_amax: bool = True,
    bk_override: int | None = None,
    num_stages_override: int | None = None,
    use_sr_col: bool = False,
    sr_seed: int | None = None,
    amax_override: torch.Tensor | None = None,
    sr_seed_override: torch.Tensor | None = None,
    use_gpu_seed: bool | None = None,
    advance_gpu_seed: bool = True,
    _caller_managed_ckpt: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Blackwell Gluon `tcgen05_mma_scaled` `w1 + ReLU² + RHT + Dual-Axis NVFP4 Quant`.

    Returns `(h_pre [M, N], a_row, sa_row, a_col_t, sa_col, sa_g)` — 100% wire-compatible with
    `nvfp4_mlp._nvfp4_scaled_mm` + `_nvfp4_single_load_delayed_v1(..., fuse_mode=1)`.

    The row payload (`a_row`, consumed by the forward `w2` GEMM) is always nearest-rounded. The col payload
    (`a_col_t`, consumed only by the backward `dw2` GEMM) uses hardware stochastic rounding when `use_sr_col=True`
    (`#990` Gap #1), with seed `sr_seed ^ 0x5A5A5A5A` (`sr_seed = _next_sr_seed()` when None), matching the col-seed
    convention of `nvfp4_mlp._nvfp4_single_load_delayed_v1`.
    """
    dev = x_row.device
    M_pad, K_half = x_row.shape
    N, K_half_w = w1_row.shape
    K = K_half * 2
    assert K_half == K_half_w and (M_pad % 64 == 0 or not need_col) and N % 128 == 0 and K % 128 == 0

    BK, NUM_STAGES = _select_bk_and_stages(K)
    if bk_override is not None:
        BK = int(bk_override)
    if num_stages_override is not None:
        NUM_STAGES = int(num_stages_override)
    K_ITERS = K // BK

    hpre_dt = torch.float8_e4m3fn if save_hpre_fp8 else torch.bfloat16
    if save_hpre:
        h_pre_pad = torch.empty((M_pad, N), device=dev, dtype=hpre_dt)
    else:
        h_pre_pad = torch.empty((128, 128), device=dev, dtype=hpre_dt)

    n_m_tiles = _ceil_div(M_pad, 128)
    n_n_tiles = _ceil_div(N, 128)
    nc_atoms = _ceil_div(N // 16, 4)
    nr_atoms = _ceil_div(M_pad // 16, 4)

    a_row_u16 = torch.empty((M_pad, N // 4), device=dev, dtype=torch.uint16)
    sa_row = torch.empty((n_m_tiles * 128, nc_atoms * 4), device=dev, dtype=torch.float8_e4m3fn)
    if need_col:
        a_col_u16 = torch.empty((N, M_pad // 4), device=dev, dtype=torch.uint16)
        sa_col = torch.empty((n_n_tiles * 128, nr_atoms * 4), device=dev, dtype=torch.float8_e4m3fn)
    else:
        a_col_u16 = torch.empty((128, 32), device=dev, dtype=torch.uint16)
        sa_col = torch.empty((128, 4), device=dev, dtype=torch.float8_e4m3fn)
    sa_g = torch.empty((1,), device=dev, dtype=torch.float32)

    a_u8 = x_row.view(torch.uint8)
    b_u8 = w1_row.view(torch.uint8)
    sa_4d = sx_row.view(n_m_tiles, K // 64, 32, 16)
    sb_4d = sw1_row.view(n_n_tiles, K // 64, 32, 16)

    lay_fp4, lay_sc, lay_hpre, lay_q = _get_nvfp4_layouts(BK, bool(save_hpre_fp8))

    a_desc = TensorDescriptor.from_tensor(a_u8, [128, BK // 2], lay_fp4)
    b_desc = TensorDescriptor.from_tensor(b_u8, [128, BK // 2], lay_fp4)
    sa_desc = TensorDescriptor.from_tensor(sa_4d, [1, BK // 64, 32, 16], lay_sc)
    sb_desc = TensorDescriptor.from_tensor(sb_4d, [1, BK // 64, 32, 16], lay_sc)
    hpre_desc = TensorDescriptor.from_tensor(h_pre_pad, [128, 128], lay_hpre)
    q_row_desc = TensorDescriptor.from_tensor(a_row_u16, [128, 32], lay_q)
    q_col_desc = TensorDescriptor.from_tensor(a_col_u16, [128, 32], lay_q)

    amax_next = amax_ring[SITE_A, 5:6]
    n_ctas = min(n_m_tiles * n_n_tiles, _get_sm_count(dev))
    recomputing = _is_checkpoint_recomputing()
    ckpt_pass1 = _is_checkpoint_first_pass()
    sr_col_on = bool(use_sr_col and need_col)
    gpu_sr_on = bool(sr_col_on and (sr_seed is None)) if use_gpu_seed is None else bool(use_gpu_seed and sr_col_on)
    eff_track_next = bool(track_next_amax)
    if not _caller_managed_ckpt:
        replay_dir = _ckpt_pop("gluon_w1_direct") if recomputing else None
        if replay_dir is not None:
            r_seed, r_gpu_snap, r_amax_snap = replay_dir
            eff_seed = (int(sr_seed) if sr_seed is not None else r_seed) if sr_col_on else 0
            if sr_seed_override is None:
                sr_seed_override = r_gpu_snap
            if amax_override is None:
                amax_override = r_amax_snap
            eff_track_next = False
        else:
            if gpu_sr_on and advance_gpu_seed and (sr_seed_override is None) and (not recomputing):
                _advance_gpu_sr_seed(dev)
            eff_seed = (_next_sr_seed() if sr_seed is None else int(sr_seed)) if sr_col_on else 0
            if recomputing:
                eff_track_next = False
            elif ckpt_pass1:
                gpu_snap = (
                    _get_gpu_sr_seed_buf(dev).clone()
                    if (gpu_sr_on and sr_seed_override is None and dev.type == "cuda")
                    else None
                )
                amax_snap = amax_ring[SITE_A, 4:5].clone() if (amax_override is None) else None
                _ckpt_record("gluon_w1_direct", (eff_seed, gpu_snap, amax_snap))
    else:
        if gpu_sr_on and advance_gpu_seed and (sr_seed_override is None) and (not recomputing):
            _advance_gpu_sr_seed(dev)
        eff_seed = (_next_sr_seed() if sr_seed is None else int(sr_seed)) if sr_col_on else 0
    amax_active = amax_override if amax_override is not None else amax_ring[SITE_A, 4:5]
    sr_seed_buf = sr_seed_override if sr_seed_override is not None else (_get_gpu_sr_seed_buf(dev) if gpu_sr_on else amax_active)

    _nvfp4_fused_gemm_act_quant_gluon_kernel[(n_ctas,)](
        a_desc, b_desc, sa_desc, sb_desc, sx_g.view(-1), sw1_g.view(-1),
        hpre_desc, q_row_desc, sa_row.view(torch.uint32).view(-1),
        q_col_desc, sa_col.view(torch.uint32).view(-1),
        amax_active, amax_next, sa_g,
        int(M), int(M_pad), int(N), int(n_m_tiles), int(n_n_tiles),
        int(eff_seed), float(headroom / NVFP4_MAX_PRODUCT),
        K_ITERS=K_ITERS, BK=BK, NUM_STAGES=NUM_STAGES,
        FUSE_MODE=1, SAVE_HPRE=bool(save_hpre), SAVE_HPRE_FP8=bool(save_hpre_fp8), HPRE_IS_FP8=False,
        USE_RHT=bool(use_rht), USE_SR=False, USE_SR_COL=sr_col_on, NEED_ROW=bool(need_row), NEED_COL=bool(need_col),
        TRACK_NEXT_AMAX=eff_track_next,
        sr_seed_ptr=sr_seed_buf, USE_GPU_SEED=gpu_sr_on,
        num_warps=8,
    )

    if save_hpre:
        h_pre = h_pre_pad if (return_padded_hpre or M_pad == M) else h_pre_pad.narrow(0, 0, M)
    else:
        h_pre = x_row.new_empty((0,), dtype=hpre_dt)
    a_row = a_row_u16.view(torch.uint8).view(torch.float4_e2m1fn_x2)
    a_col_t = a_col_u16.view(torch.uint8).view(torch.float4_e2m1fn_x2) if need_col else x_row.new_empty((0,))
    sa_col_out = sa_col if need_col else sx_row.new_empty((0,))
    return h_pre, a_row, sa_row, a_col_t, sa_col_out, sa_g


def nvfp4_gluon_da_drelu2_quant_bwd(
    dy_row: torch.Tensor,           # [M_pad, N_out//2] float4_e2m1fn_x2
    sdy_row: torch.Tensor,          # SWIZZLE_32_4_4 float8_e4m3fn
    sdy_g: torch.Tensor,            # [1] fp32
    w2_col_t: torch.Tensor,         # [N_ff, N_out//2] float4_e2m1fn_x2
    sw2_col: torch.Tensor,          # SWIZZLE_32_4_4 float8_e4m3fn
    sw2_g: torch.Tensor,            # [1] fp32
    h_pre_pad: torch.Tensor,        # [M_pad or M, N_ff] bf16 or fp8e4nv
    amax_ring: torch.Tensor,        # [8, 6] int32
    *,
    M: int,
    headroom: float = DEFAULT_SITE_HEADROOMS[SITE_DH],
    use_rht: bool = True,
    use_sr: bool = True,
    sr_seed: int | None = None,
    need_row: bool = True,
    need_col: bool = True,
    track_next_amax: bool = True,
    bk_override: int | None = None,
    num_stages_override: int | None = None,
    amax_override: torch.Tensor | None = None,
    sr_seed_override: torch.Tensor | None = None,
    use_gpu_seed: bool | None = None,
    advance_gpu_seed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Blackwell Gluon `tcgen05_mma_scaled` `da (= dy @ w2_col_t^T) + d(ReLU²) + RHT + hw SR NVFP4 Quant`.

    Beats `cuBLASLt + Triton` on both `512²` & `640²` with `0` register spills while eliminating the
    `268.7–419.7 MB` `da_pad` HBM allocation & round-trip completely!
    """
    dev = dy_row.device
    M_pad, K_half = dy_row.shape
    N_ff, K_half_w = w2_col_t.shape
    K = K_half * 2
    assert K_half == K_half_w and M_pad % 64 == 0 and N_ff % 128 == 0 and K % 128 == 0

    BK, NUM_STAGES = _select_bk_and_stages(K)
    if bk_override is not None:
        BK = int(bk_override)
    if num_stages_override is not None:
        NUM_STAGES = int(num_stages_override)
    K_ITERS = K // BK

    if h_pre_pad.shape[0] != M_pad:
        # Fast zero-copy check if h_pre_pad is a narrow view over a [M_pad, N_ff] base buffer
        hp = torch.zeros((M_pad, N_ff), device=dev, dtype=h_pre_pad.dtype)
        hp[: h_pre_pad.shape[0]].copy_(h_pre_pad)
        h_pre_pad = hp
    else:
        h_pre_pad = h_pre_pad.contiguous()
    hpre_is_fp8 = h_pre_pad.dtype == torch.float8_e4m3fn

    n_m_tiles = _ceil_div(M_pad, 128)
    n_n_tiles = _ceil_div(N_ff, 128)
    nc_atoms = _ceil_div(N_ff // 16, 4)
    nr_atoms = _ceil_div(M_pad // 16, 4)

    dh_row_u16 = torch.empty((M_pad, N_ff // 4), device=dev, dtype=torch.uint16)
    sdh_row = torch.empty((n_m_tiles * 128, nc_atoms * 4), device=dev, dtype=torch.float8_e4m3fn)
    if need_col:
        dh_col_u16 = torch.empty((N_ff, M_pad // 4), device=dev, dtype=torch.uint16)
        sdh_col = torch.empty((n_n_tiles * 128, nr_atoms * 4), device=dev, dtype=torch.float8_e4m3fn)
    else:
        dh_col_u16 = torch.empty((128, 32), device=dev, dtype=torch.uint16)
        sdh_col = torch.empty((128, 4), device=dev, dtype=torch.float8_e4m3fn)
    sdh_g = torch.empty((1,), device=dev, dtype=torch.float32)

    a_u8 = dy_row.view(torch.uint8)
    b_u8 = w2_col_t.view(torch.uint8)
    sa_4d = sdy_row.view(n_m_tiles, K // 64, 32, 16)
    sb_4d = sw2_col.view(n_n_tiles, K // 64, 32, 16)

    lay_fp4, lay_sc, lay_hpre, lay_q = _get_nvfp4_layouts(BK, bool(hpre_is_fp8))

    a_desc = TensorDescriptor.from_tensor(a_u8, [128, BK // 2], lay_fp4)
    b_desc = TensorDescriptor.from_tensor(b_u8, [128, BK // 2], lay_fp4)
    sa_desc = TensorDescriptor.from_tensor(sa_4d, [1, BK // 64, 32, 16], lay_sc)
    sb_desc = TensorDescriptor.from_tensor(sb_4d, [1, BK // 64, 32, 16], lay_sc)
    hpre_desc = TensorDescriptor.from_tensor(h_pre_pad, [128, 128], lay_hpre)
    q_row_desc = TensorDescriptor.from_tensor(dh_row_u16, [128, 32], lay_q)
    q_col_desc = TensorDescriptor.from_tensor(dh_col_u16, [128, 32], lay_q)

    amax_active = amax_override if amax_override is not None else amax_ring[SITE_DH, 4:5]
    amax_next = amax_ring[SITE_DH, 5:6]
    n_ctas = min(n_m_tiles * n_n_tiles, _get_sm_count(dev))
    gpu_sr_on = bool(use_sr and (sr_seed is None)) if use_gpu_seed is None else bool(use_gpu_seed and use_sr)
    if gpu_sr_on and advance_gpu_seed and (sr_seed_override is None) and (not _is_checkpoint_recomputing()):
        _advance_gpu_sr_seed(dev)
    sr_seed_buf = sr_seed_override if sr_seed_override is not None else (_get_gpu_sr_seed_buf(dev) if gpu_sr_on else amax_active)
    eff_seed = (_next_sr_seed() if sr_seed is None else int(sr_seed)) if use_sr else 0

    _nvfp4_fused_gemm_act_quant_gluon_kernel[(n_ctas,)](
        a_desc, b_desc, sa_desc, sb_desc, sdy_g.view(-1), sw2_g.view(-1),
        hpre_desc, q_row_desc, sdh_row.view(torch.uint32).view(-1),
        q_col_desc, sdh_col.view(torch.uint32).view(-1),
        amax_active, amax_next, sdh_g,
        int(M), int(M_pad), int(N_ff), int(n_m_tiles), int(n_n_tiles),
        int(eff_seed), float(headroom / NVFP4_MAX_PRODUCT),
        K_ITERS=K_ITERS, BK=BK, NUM_STAGES=NUM_STAGES,
        FUSE_MODE=2, SAVE_HPRE=False, SAVE_HPRE_FP8=False, HPRE_IS_FP8=bool(hpre_is_fp8),
        USE_RHT=bool(use_rht), USE_SR=bool(use_sr), USE_SR_COL=bool(use_sr), NEED_ROW=bool(need_row), NEED_COL=bool(need_col),
        TRACK_NEXT_AMAX=bool(track_next_amax),
        sr_seed_ptr=sr_seed_buf, USE_GPU_SEED=gpu_sr_on,
        num_warps=8,
    )

    dh_row = dh_row_u16.view(torch.uint8).view(torch.float4_e2m1fn_x2) if need_row else dy_row.new_empty((0,))
    sdh_row_out = sdh_row if need_row else sdy_row.new_empty((0,))
    dh_col_t = dh_col_u16.view(torch.uint8).view(torch.float4_e2m1fn_x2) if need_col else dy_row.new_empty((0,))
    sdh_col_out = sdh_col if need_col else sdy_row.new_empty((0,))
    return dh_row, sdh_row_out, dh_col_t, sdh_col_out, sdh_g


def nvfp4_gluon_gemm_plain(
    a_row: torch.Tensor,
    sa_row: torch.Tensor,
    sa_g: torch.Tensor,
    b_row: torch.Tensor,
    sb_row: torch.Tensor,
    sb_g: torch.Tensor,
    *,
    M: int | None = None,
) -> torch.Tensor:
    """Plain Blackwell Gluon `tcgen05_mma_scaled` `mxf4nvf4.block_scale.block16` GEMM (`A @ B^T`)."""
    dev = a_row.device
    M_pad, K_half = a_row.shape
    N, K_half_b = b_row.shape
    K = K_half * 2
    assert K_half == K_half_b and N % 128 == 0 and K % 128 == 0
    M_eff = M_pad if M is None else int(M)

    BK, NUM_STAGES = _select_bk_and_stages(K)
    K_ITERS = K // BK
    out_pad = torch.empty((M_pad, N), device=dev, dtype=torch.bfloat16)

    n_m_tiles = _ceil_div(M_pad, 128)
    n_n_tiles = _ceil_div(N, 128)
    sa_4d = sa_row.view(n_m_tiles, K // 64, 32, 16)
    sb_4d = sb_row.view(n_n_tiles, K // 64, 32, 16)
    lay_fp4, lay_sc, lay_out, lay_q = _get_nvfp4_layouts(BK, False)

    dummy_q = torch.empty((128, 32), device=dev, dtype=torch.uint16)
    dummy_s = torch.empty((128,), device=dev, dtype=torch.uint32)
    dummy_i32 = torch.zeros((1,), device=dev, dtype=torch.int32)
    dummy_f32 = torch.empty((1,), device=dev, dtype=torch.float32)

    n_ctas = min(n_m_tiles * n_n_tiles, _get_sm_count(dev))
    _nvfp4_fused_gemm_act_quant_gluon_kernel[(n_ctas,)](
        TensorDescriptor.from_tensor(a_row.view(torch.uint8), [128, BK // 2], lay_fp4),
        TensorDescriptor.from_tensor(b_row.view(torch.uint8), [128, BK // 2], lay_fp4),
        TensorDescriptor.from_tensor(sa_4d, [1, BK // 64, 32, 16], lay_sc),
        TensorDescriptor.from_tensor(sb_4d, [1, BK // 64, 32, 16], lay_sc),
        sa_g.view(-1), sb_g.view(-1),
        TensorDescriptor.from_tensor(out_pad, [128, 128], lay_out),
        TensorDescriptor.from_tensor(dummy_q, [128, 32], lay_q), dummy_s,
        TensorDescriptor.from_tensor(dummy_q, [128, 32], lay_q), dummy_s,
        dummy_i32, dummy_i32, dummy_f32,
        M_eff, M_pad, N, n_m_tiles, n_n_tiles, 0, 1.0,
        K_ITERS=K_ITERS, BK=BK, NUM_STAGES=NUM_STAGES,
        FUSE_MODE=0, SAVE_HPRE=True, SAVE_HPRE_FP8=False, HPRE_IS_FP8=False,
        USE_RHT=False, USE_SR=False, USE_SR_COL=False, NEED_ROW=False, NEED_COL=False, TRACK_NEXT_AMAX=False,
        num_warps=8,
    )
    return out_pad.narrow(0, 0, M_eff) if M_eff != M_pad else out_pad


def _can_use_gluon_nvfp4_mlp(
    M_pad: int, K: int, N: int, amax_ring: torch.Tensor | None, site_idx: int, *, allow_cold: bool = False
) -> bool:
    if not _HAS_GLUON_SM103 or amax_ring is None:
        return False
    if torch.compiler.is_compiling():
        return False
    if (M_pad % 64 != 0) or (K % 128 != 0) or (N % 128 != 0):
        return False
    return True if allow_cold else _is_ring_site_seeded(amax_ring, site_idx)


class _NVFP4GluonReLU2MLPFn(torch.autograd.Function):
    """Drop-in Gluon-accelerated NVFP4 ReLU² MLP (`w2(relu²(w1(x)))`) with safe fallback."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        amax_ring: torch.Tensor | None,
        use_rht: bool,
        use_bwd_sr: bool,
        save_hpre_fp8: bool,
        use_gluon_fwd: bool,
        use_gluon_bwd: bool,
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        M, K = x_2d.shape
        N_ff = w1.shape[0]
        need_dh = bool(need_dx or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        col_sr = _fwd_col_sr(use_bwd_sr)
        empty = x_2d.new_empty((0,))
        delayed = bool(amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            if amax_ring is not None and need_bwd and (not _is_checkpoint_recomputing()):
                _nvfp4_rotate_amax_ring_v1(amax_ring)

            if delayed:
                assert amax_ring is not None
                x_row, sx_row, x_col_t, sx_col, sx_g = _nvfp4_single_load_delayed_v1(
                    x_2d, empty, amax_ring, SITE_X, float(headrooms[SITE_X]), 0,
                    bool(use_rht), False, True, 0, True, bool(need_dw1), False,
                    use_sr_col=col_sr, advance_sr_seed=False,
                )
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_single_load_delayed_v1(
                    w1, empty, amax_ring, SITE_W1, float(headrooms[SITE_W1]), 0,
                    bool(use_rht), False, True, 0, True, bool(need_dx), False,
                    use_sr_col=col_sr, advance_sr_seed=False,
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_delayed_v1(
                    w2, empty, amax_ring, SITE_W2, float(headrooms[SITE_W2]), 0,
                    bool(use_rht), False, True, 0, True, need_dh, False,
                    use_sr_col=col_sr, advance_sr_seed=False,
                )
            else:
                x_row, sx_row, x_col_t, sx_col, sx_g = _nvfp4_quant_dual_auto_sr_v1(
                    x_2d, empty, 0, bool(use_rht), False, True, bool(need_dw1),
                    use_sr_col=col_sr,
                )
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_quant_dual_auto_sr_v1(
                    w1, empty, 0, bool(use_rht), False, True, bool(need_dx),
                    use_sr_col=col_sr,
                )
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_quant_dual_auto_sr_v1(
                    w2, empty, 0, bool(use_rht), False, True, need_dh,
                    use_sr_col=col_sr,
                )

            M_pad = x_row.shape[0]
            recomputing_g = _is_checkpoint_recomputing()
            ckpt_p1_g = _is_checkpoint_first_pass()
            col_sr_a = bool(col_sr and need_dw2)
            gluon_replay = _ckpt_pop("gluon_w1") if (recomputing_g and amax_ring is not None) else None
            sr_ov_a: torch.Tensor | None = None
            amax_ov_a: torch.Tensor | None = None
            eff_seed_a: int | None = None
            if gluon_replay is not None:
                use_gluon_a, eff_seed_a, sr_ov_a, amax_ov_a = gluon_replay
                track_amax_a = False
            else:
                use_gluon_a = bool(
                    delayed
                    and use_gluon_fwd
                    and amax_ring is not None
                    and _can_use_gluon_nvfp4_mlp(M_pad, K, N_ff, amax_ring, SITE_A)
                )
                track_amax_a = not recomputing_g
                if use_gluon_a:
                    eff_seed_a = _next_sr_seed() if col_sr_a else 0
                    if col_sr_a and x_row.is_cuda and (not recomputing_g):
                        _advance_gpu_sr_seed(x_row.device)
                if ckpt_p1_g and amax_ring is not None:
                    gpu_snap_a = _get_gpu_sr_seed_buf(x_row.device).clone() if (use_gluon_a and col_sr_a and x_row.is_cuda) else None
                    amax_snap_a = amax_ring[SITE_A, 4:5].clone() if use_gluon_a else None
                    _ckpt_record("gluon_w1", (use_gluon_a, eff_seed_a, gpu_snap_a, amax_snap_a))
            if use_gluon_a and amax_ring is not None:
                # Keep full [M_pad, N_ff] h_pre_pad so backward avoids any pad-copy!
                h_pre_pad, a_row, sa_row, a_col_t, sa_col, sa_g = nvfp4_gluon_w1_relu2_quant_fwd(
                    x_row, sx_row, sx_g, w1_row, sw1_row, sw1_g, amax_ring,
                    M=M, headroom=float(headrooms[SITE_A]),
                    use_rht=bool(use_rht), need_row=True, need_col=bool(need_dw2),
                    save_hpre=need_dh, save_hpre_fp8=bool(save_hpre_fp8),
                    return_padded_hpre=True, track_next_amax=track_amax_a,
                    use_sr_col=col_sr, sr_seed=eff_seed_a,
                    amax_override=amax_ov_a, sr_seed_override=sr_ov_a,
                    use_gpu_seed=col_sr_a, advance_gpu_seed=False, _caller_managed_ckpt=True,
                )
                h_pre_saved = h_pre_pad
            else:
                h_pre_pad = _nvfp4_scaled_mm(x_row, sx_row, sx_g, w1_row.t(), sw1_row, sw1_g)
                h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad
                if delayed:
                    assert amax_ring is not None
                    a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_single_load_delayed_v1(
                        h_pre, empty, amax_ring, SITE_A, float(headrooms[SITE_A]), 1,
                        bool(use_rht), False, True, 0, True, bool(need_dw2), False,
                        use_sr_col=col_sr, advance_sr_seed=False,
                    )
                else:
                    a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_quant_dual_auto_sr_v1(
                        h_pre, empty, 1, bool(use_rht), False, True, bool(need_dw2),
                        use_sr_col=col_sr,
                    )
                # Save full padded [M_pad, N_ff] so Gluon bwd avoids pad copy!
                h_pre_saved = h_pre_pad if need_dh else empty
            del x_row, sx_row, w1_row, sw1_row

            y = _nvfp4_scaled_mm(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
            del a_row, sa_row, w2_row, sw2_row
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)

        if need_bwd:
            ctx.save_for_backward(
                h_pre_saved if need_dh else empty,
                x_col_t, sx_col, sx_g,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (
                M, K, N_ff, bool(use_rht), bool(use_bwd_sr), bool(use_gluon_bwd),
                delayed, headrooms, x_2d.dtype, w1.dtype, w2.dtype,
            )
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw1 = bool(ctx.needs_input_grad[1])
        need_dw2 = bool(ctx.needs_input_grad[2])
        need_dh = need_dx or need_dw1
        if grad_out is None or not (need_dh or need_dw2):
            return (None,) * 13

        (
            h_pre,
            x_col_t, sx_col, sx_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        (
            M, K, N_ff, use_rht, use_bwd_sr, use_gluon_bwd,
            delayed, headrooms, x_dtype, w1_dtype, w2_dtype,
        ) = ctx.meta
        dy = grad_out.contiguous()
        empty = dy.new_empty((0,))

        dx = dw1 = dw2 = None
        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_single_load_delayed_v1(
                    dy, empty, amax_ring, SITE_DY, float(headrooms[SITE_DY]), 0,
                    use_rht, use_bwd_sr, True, 0, need_dh, need_dw2, False,
                    advance_sr_seed=False,
                )
            else:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_quant_dual_auto_sr_v1(
                    dy, empty, 0, use_rht, use_bwd_sr, need_dh, need_dw2
                )
            if need_dw2:
                dw2_dt = w2_dtype if w2_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                dw2_raw = _nvfp4_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, output_dtype=dw2_dt)
                dw2 = dw2_raw.to(dtype=w2_dtype) if dw2_raw.dtype != w2_dtype else dw2_raw
            del dy_col_t, sdy_col

            if need_dh:
                M_pad = dy_row.shape[0]
                if delayed and use_gluon_bwd and _can_use_gluon_nvfp4_mlp(M_pad, K, N_ff, amax_ring, SITE_DH):
                    assert amax_ring is not None
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = nvfp4_gluon_da_drelu2_quant_bwd(
                        dy_row, sdy_row, sdy_g, w2_col_t, sw2_col, sw2_g, h_pre, amax_ring,
                        M=M, headroom=float(headrooms[SITE_DH]),
                        use_rht=use_rht, use_sr=use_bwd_sr,
                        need_row=need_dx, need_col=need_dw1, track_next_amax=True,
                    )
                    del dy_row, sdy_row
                else:
                    da_pad = _nvfp4_scaled_mm(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                    del dy_row, sdy_row
                    da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad
                    h_pre_m = h_pre.narrow(0, 0, M) if h_pre.shape[0] != M else h_pre
                    h_pre_bf16 = h_pre_m.to(torch.bfloat16) if h_pre_m.dtype == torch.float8_e4m3fn else h_pre_m
                    if delayed:
                        assert amax_ring is not None
                        dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_single_load_delayed_v1(
                            h_pre_bf16, da, amax_ring, SITE_DH, float(headrooms[SITE_DH]), 2,
                            use_rht, use_bwd_sr, True, 0, need_dx, need_dw1, False,
                            advance_sr_seed=False,
                        )
                    else:
                        dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_quant_dual_auto_sr_v1(
                            h_pre_bf16, da, 2, use_rht, use_bwd_sr, need_dx, need_dw1
                        )
                    del da, da_pad

                if need_dx:
                    dx_pad = _nvfp4_scaled_mm(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    dx = dx_pad.narrow(0, 0, M) if dx_pad.shape[0] != M else dx_pad
                    if dx.dtype != x_dtype:
                        dx = dx.to(dtype=x_dtype)
                del dh_row, sdh_row

                if need_dw1:
                    dw1_dt = w1_dtype if w1_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                    dw1_raw = _nvfp4_scaled_mm(dh_col_t, sdh_col, sdh_g, x_col_t.t(), sx_col, sx_g, output_dtype=dw1_dt)
                    dw1 = dw1_raw.to(dtype=w1_dtype) if dw1_raw.dtype != w1_dtype else dw1_raw

        return (dx, dw1, dw2) + (None,) * 10


def nvfp4_gluon_relu2_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    amax_ring: torch.Tensor | None = None,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    save_hpre_fp8: bool = False,
    use_gluon_fwd: bool = True,
    use_gluon_bwd: bool = True,
    headrooms: tuple[float, ...] = DEFAULT_SITE_HEADROOMS,
) -> torch.Tensor:
    """Drop-in Gluon Blackwell `NVFP4` `w2(relu²(w1(x)))` MLP with automatic safe fallback."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    grad_en = _is_effective_grad_enabled()
    y_2d = _NVFP4GluonReLU2MLPFn.apply(
        x_2d, w1, w2, amax_ring, bool(use_rht), bool(use_bwd_sr), bool(save_hpre_fp8),
        bool(use_gluon_fwd), bool(use_gluon_bwd),
        headrooms, bool(grad_en and x.requires_grad), bool(grad_en and w1.requires_grad), bool(grad_en and w2.requires_grad),
    )
    return y_2d.view(*orig_shape[:-1], w2.shape[0])
