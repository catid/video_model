"""Task G13-B: next non-roofline hotspots of the 400M H4-K4 HHAAHHAA stack (post G11 + G12-B + G12-B-Gluon), sm_103a.

(1) NVFP4 dense-MLP fused `w1 + ReLU^2 / d(ReLU^2) + RHT + dual NVFP4 quant` Gluon kernel (drop-in for
    `second_opt.vos.nvfp4_mlp_gluon_sm103.nvfp4_gluon_w1_relu2_quant_fwd` / `nvfp4_gluon_da_drelu2_quant_bwd`, the
    module attributes every caller looks up at call time). Same warp-specialized persistent 1-CTA 128x128 tcgen05
    block-scaled design, all changes bit-exact (287/287 parity cases):
      * 4-stage BK=256 TMA/MMA ring (was 2 stages; TMA-latency bound). Opaque runtime stage index on the SMEM
        descriptors keeps LICM from spilling the 48-reg MMA warp.
      * Epilogue ~28% fewer SASS instructions/tile: RHT-16 as one inline-PTX block (sign flips folded into exact
        operand negations, f32x2 stages 2-4, explicit `.rn`, no contraction), E4M3 ceil scale on the f32 bits
        (== RN cast + bump for t in [0, 448]), strength-reduced SR hash (base % 16 == 0), packed alpha/quant
        multiplies, satfinite clamp instead of the redundant post-ReLU min, last-M-tile-only row masking, partial
        `tma.store_wait`, direct scale-byte stores.
    1 CTA/SM persistent, SMEM 214,116 B fwd / 214,124 B bwd at the production config (<= 227 KiB rule for persistent
    tcgen05 GEMMs, coordinator #2392), TMEM 512 cols, 168 regs, 0/0/0 B spills (-O3 & RA2), no float atomics (the
    original's int `atomic_max` amax tracking is kept). `ptx_barrier_scan.scan()` reports exactly the one finding the
    ORIGINAL kernel also has: Triton's warp_specialize partition dispatcher (`ld.shared` partition id -> `brx.idx`
    around `barrier.sync 1`), i.e. 0 new findings.

Public API:
    install_g13_kernel_opts(model=None, *, nvfp4_fc1=True) -> report      (refcounted, buried-safe)
    uninstall_g13_kernel_opts(model=None) -> report
"""
from __future__ import annotations

import inspect
import threading


from typing import Any

import torch

from second_opt.vos.fp8_linear import _ceil_div
from second_opt.vos.nvfp4_mlp import (
    DEFAULT_SITE_HEADROOMS,
    NVFP4_MAX_PRODUCT,
    SITE_A,
    SITE_DH,
    _advance_gpu_sr_seed,
    _ckpt_pop,
    _ckpt_record,
    _get_gpu_sr_seed_buf,
    _is_checkpoint_first_pass,
    _is_checkpoint_recomputing,
    _next_sr_seed,
)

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

# (+1,-1,+1,+1, -1,+1,-1,-1, +1,+1,-1,+1, -1,-1,-1,+1) -> neg bitmask 0x74D2 (matches nvfp4_mlp._RHT16_SIGNS_PY)
RHT16_NEG_MASK = 0x74D2


def rht16_asm() -> str:
    """16 outputs ($0..$15), 16 inputs ($16..$31).

    Exactly reproduces `_rht16_butterfly_packed_128x64`:
      x *= s  (exact sign flips; folded into stage-1 operand negations)
      stage1 stride1: (a+b, a-b)  [scalar FADD with sign modifiers]
      stage2 stride2, stage3 stride4, stage4 stride8 (*0.25): packed f32x2, natural register pairs.
    All ops are explicit `.rn` (no contraction) -- identical IEEE results to the original
    mul.f32x2/add.f32x2/sub.f32x2 sequence (no FFMA in the original SASS).
    """
    L = ["{", ".reg .f32 n<16>, t<16>;", ".reg .b64 p<8>, q<8>, r<8>, w<8>;"]
    xin = [f"${16 + i}" for i in range(16)]
    xs = []
    for i in range(16):
        if (RHT16_NEG_MASK >> i) & 1:
            L.append(f"neg.f32 n{i}, {xin[i]};")
            xs.append(f"n{i}")
        else:
            xs.append(xin[i])
    for j in range(8):
        a, b = xs[2 * j], xs[2 * j + 1]
        L.append(f"add.rn.f32 t{2 * j}, {a}, {b};")
        L.append(f"sub.rn.f32 t{2 * j + 1}, {a}, {b};")
    for j in range(8):
        L.append(f"mov.b64 p{j}, {{t{2 * j}, t{2 * j + 1}}};")
    # stage 2 (stride 2 elements = 1 pair): pairs (2k, 2k+1)
    for k in range(4):
        L.append(f"add.rn.f32x2 q{2 * k}, p{2 * k}, p{2 * k + 1};")
        L.append(f"sub.rn.f32x2 q{2 * k + 1}, p{2 * k}, p{2 * k + 1};")
    # stage 3 (stride 4 elements = 2 pairs): within each group of 4 pairs, (g+0,g+2), (g+1,g+3)
    for g in (0, 4):
        for rr in (0, 1):
            L.append(f"add.rn.f32x2 r{g + rr}, q{g + rr}, q{g + rr + 2};")
            L.append(f"sub.rn.f32x2 r{g + rr + 2}, q{g + rr}, q{g + rr + 2};")
    # stage 4 (stride 8 elements = 4 pairs) then *0.25
    for rr in range(4):
        L.append(f"add.rn.f32x2 w{rr}, r{rr}, r{rr + 4};")
        L.append(f"sub.rn.f32x2 w{rr + 4}, r{rr}, r{rr + 4};")
    L.append(".reg .b64 qc;")
    L.append("mov.b64 qc, 0x3E8000003E800000;")
    for j in range(8):
        L.append(f"mul.rn.f32x2 w{j}, w{j}, qc;")
        L.append(f"mov.b64 {{${2 * j}, ${2 * j + 1}}}, w{j};")
    L.append("}")
    return "\n".join(L)


RHT16_CONSTRAINTS = ",".join(["=f"] * 16 + ["f"] * 16)



_RHT16_ASM = gl.constexpr(rht16_asm())
_RHT16_CONS = gl.constexpr(RHT16_CONSTRAINTS)


@gluon.jit
def _rht16_fast(x_3d):
    """Bit-exact `x_3d @ Q16` for `[128, 4, 16]` fp32 (thread owns whole 16-blocks)."""
    return gl.inline_asm_elementwise(
        asm=_RHT16_ASM,
        constraints=_RHT16_CONS,
        args=[x_3d],
        dtype=gl.float32,
        is_pure=True,
        pack=16,
    )


@gluon.jit
def _quant_e2m1_pack64_u16_hw(u_2d, sr_seed_u32, row_base, col_q4_base, stride_q4, USE_SR: gl.constexpr):
    ev, od = gl.split(gl.reshape(u_2d, (128, 32, 2)))
    a0, a2 = gl.split(gl.reshape(ev, (128, 16, 2)))
    a1, a3 = gl.split(gl.reshape(od, (128, 16, 2)))
    if USE_SR:
        r_idx = gl.arange(0, 128, layout=gl.SliceLayout(1, a0.type.layout)).to(gl.uint32)
        c_idx = gl.arange(0, 16, layout=gl.SliceLayout(0, a0.type.layout)).to(gl.uint32)
        # Bit-exact strength reduction of `((row*stride + col_base + c) ^ seed) * C1` (mod 2^32):
        # base = row*stride + col_base is a multiple of 16 (stride, col_base are multiples of 16; host-asserted) and
        # c < 16, so base + c == base | c, hence (base + c) ^ seed == (base ^ (seed & ~15)) | (c ^ (seed & 15))
        # == (base ^ (seed & ~15)) + (c ^ (seed & 15)), and the product distributes over that sum.
        base = (row_base + r_idx) * stride_q4 + col_q4_base
        h_row = (base ^ (sr_seed_u32 & 0xFFFFFFF0)) * 0x27D4EB2D
        k_col = (c_idx ^ (sr_seed_u32 & 0xF)) * 0x27D4EB2D
        h = h_row[:, None] + k_col[None, :]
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
    s_rn = t.to(gl.float8e4nv)
    s_u8 = gl.cast(s_rn, gl.uint8, bitcast=True)
    s_up = gl.where((s_rn.to(gl.float32) < t) & (s_u8 < 0x7E), s_u8 + 1, s_u8)
    return gl.cast(s_up, gl.float8e4nv, bitcast=True)


@gluon.jit
def _g13_quant_and_store_128x64(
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
    v3d = gl.reshape(val_64, (128, 4, 16))
    if USE_RHT:
        v3d = _rht16_fast(gl.where(gl.abs(v3d) <= 3.4028234663852886e38, v3d, 0.0))
    av = gl.abs(v3d)
    bm = gl.max(gl.where(av <= 3.4028234663852886e38, av, 0.0), axis=2)  # [128, 4]
    bm_clean = bm
    sb_tgt = gl.minimum(gl.maximum(bm * inv_6_sglob, 0.0), 448.0)
    # == decode(_e4m3_ceil_scale(sb_tgt)) exactly: for t in [0, 448] (never NaN: max() drops NaN) the original
    # "RN cast, bump one code if it decoded below t" is the smallest E4M3 value >= t. Normal range (t >= 2^-6):
    # round the f32 mantissa up to 3 bits on the bit pattern; subnormal range: ceil(t * 2^9) * 2^-9.
    t_bits = gl.cast(sb_tgt, gl.uint32, bitcast=True)
    up_norm = gl.cast((t_bits + 0xFFFFF) & 0xFFF00000, gl.float32, bitcast=True)
    up_sub = gl.ceil(sb_tgt * 512.0) * 0.001953125
    sb_f = gl.where(sb_tgt >= 0.015625, up_norm, up_sub)
    sb = sb_f.to(gl.float8e4nv)  # exact (representable)
    se = sb_f * s_glob
    ie = gl.where(se > 0.0, 1.0 / se, 0.0)
    u_2d = gl.reshape(blackwell.mul2(v3d, ie[:, :, None]), (128, 64))
    q_u16 = _quant_e2m1_pack64_u16_hw(
        u_2d, sr_seed_u32, row_base_u32, col_q4_base_u32, stride_q4_u32, USE_SR=USE_SR
    )
    # Scale bytes straight to the SWIZZLE_32_4_4 layout (byte blk of u32 word `swiz`), works for any warp count.
    su8 = gl.cast(sb, gl.uint8, bitcast=True)  # [128, 4]
    r_p = gl.arange(0, 128, layout=gl.SliceLayout(1, su8.type.layout)).to(gl.int64)
    b_p = gl.arange(0, 4, layout=gl.SliceLayout(0, su8.type.layout)).to(gl.int64)
    swiz_u32 = (r_p % 32) * 4 + (r_p // 32)
    u32_offs = (tile_outer_i64 * n_inner_atoms + atom_idx_i64) * 128 + swiz_u32
    s_u8_ptr = gl.cast(s_u32_ptr, gl.pointer_type(gl.uint8), bitcast=True)
    gl.store(s_u8_ptr + (u32_offs[:, None] * 4 + b_p[None, :]), su8, mask=atom_idx_i64 < n_inner_atoms)
    return q_u16, bm_clean


@gluon.jit
def _tile_coords(tile_id, n_m_tiles, n_n_tiles, GROUP_M: gl.constexpr):
    num_in_grp = GROUP_M * n_n_tiles
    grp_id = tile_id // num_in_grp
    first_m = grp_id * GROUP_M
    grp_m_sz = gl.minimum(n_m_tiles - first_m, GROUP_M)
    rem = tile_id - grp_id * num_in_grp
    return first_m + (rem % grp_m_sz), rem // grp_m_sz


@gluon.jit
def _g13_producer(a_desc, b_desc, sa_desc, sb_desc, a_smem, b_smem, sa_smem, sb_smem, load_bars, free_bars,
                 n_m_tiles, n_n_tiles, K_ITERS: gl.constexpr, BK: gl.constexpr, NUM_STAGES: gl.constexpr,
                 GROUP_M: gl.constexpr):
    BK_HALF: gl.constexpr = BK // 2
    BK_ATOMS: gl.constexpr = BK // 64
    NUM_TILES = n_m_tiles * n_n_tiles
    nbytes: gl.constexpr = (a_desc.nbytes_per_cta + b_desc.nbytes_per_cta
                            + sa_desc.nbytes_per_cta + sb_desc.nbytes_per_cta)
    pid = gl.program_id(0)
    n_progs = gl.num_programs(0)
    it = 0
    for tile_id in range(pid, NUM_TILES, n_progs):
        tile_m, tile_n = _tile_coords(tile_id, n_m_tiles, n_n_tiles, GROUP_M)
        for k in range(K_ITERS):
            s = it % NUM_STAGES
            ph = (it // NUM_STAGES) & 1
            mbarrier.wait(free_bars.index(s), ph ^ 1)
            bar = load_bars.index(s)
            mbarrier.expect(bar, nbytes)
            tma.async_load(a_desc, [tile_m * 128, k * BK_HALF], bar, a_smem.index(s))
            tma.async_load(b_desc, [tile_n * 128, k * BK_HALF], bar, b_smem.index(s))
            tma.async_load(sa_desc, [tile_m, k * BK_ATOMS, 0, 0], bar, sa_smem.index(s))
            tma.async_load(sb_desc, [tile_n, k * BK_ATOMS, 0, 0], bar, sb_smem.index(s))
            it += 1


@gluon.jit
def _g13_mma(a_smem, b_smem, sa_smem, sb_smem, acc_tmem, sa_tmem, sb_tmem, load_bars, free_bars, acc_full, acc_empty,
            n_m_tiles, n_n_tiles, K_ITERS: gl.constexpr, BK: gl.constexpr, NUM_STAGES: gl.constexpr,
            NUM_ACC: gl.constexpr):
    BK_SCALES: gl.constexpr = BK // 16
    BK_ATOMS: gl.constexpr = BK // 64
    WAVES: gl.constexpr = K_ITERS // NUM_STAGES
    gl.static_assert(K_ITERS % NUM_STAGES == 0)
    NUM_TILES = n_m_tiles * n_n_tiles
    pid = gl.program_id(0)
    n_progs = gl.num_programs(0)
    load_phase = 0
    t = 0
    zero = pid // n_progs  # == 0 at runtime; opaque to the compiler (keeps smem descriptors out of LICM)
    for tile_id in range(pid, NUM_TILES, n_progs):
        ai = t % NUM_ACC
        mbarrier.wait(acc_empty.index(ai), ((t // NUM_ACC) & 1) ^ 1)
        acc = acc_tmem.index(ai)
        for w in range(WAVES):
            wz = w * zero
            for s in gl.static_range(NUM_STAGES):
                k = w * NUM_STAGES + s
                sd = s + wz
                mbarrier.wait(load_bars.index(s), load_phase)
                sa_view = sa_smem.index(sd).reshape((1, BK_ATOMS, 32, 4, 4)).permute((0, 3, 2, 1, 4)).reshape((128, BK_SCALES))
                sb_view = sb_smem.index(sd).reshape((1, BK_ATOMS, 32, 4, 4)).permute((0, 3, 2, 1, 4)).reshape((128, BK_SCALES))
                sa_t = sa_tmem.slice(s * BK_SCALES, BK_SCALES)
                sb_t = sb_tmem.slice(s * BK_SCALES, BK_SCALES)
                tcgen05_copy(sa_view, sa_t)
                tcgen05_copy(sb_view, sb_t)
                tcgen05_mma_scaled(
                    a_smem.index(sd), b_smem.index(sd).permute((1, 0)), acc, sa_t, sb_t,
                    "e2m1", "e2m1", use_acc=(k > 0),
                    mbarriers=[free_bars.index(s), acc_full.index(ai)],
                    mbarrier_preds=[True, k == K_ITERS - 1],
                )
            load_phase ^= 1
        t += 1


@gluon.jit
def _g13_epilogue(
    hpre_desc, q_row_desc, s_row_u32_ptr, q_col_desc, s_col_u32_ptr,
    hpre_smem, q_row_smem, tr_smem, q_col_smem,
    acc_tmem, acc_full_bars, acc_empty_bars, hpre_bar,
    sa_g_ptr, sb_g_ptr, amax_i32_ptr, next_amax_i32_ptr, s_out_g_ptr, sr_seed_ptr,
    M, M_pad, N, n_m_tiles, n_n_tiles, sr_seed, scale_mult,
    NUM_ACC: gl.constexpr, FUSE_MODE: gl.constexpr, SAVE_HPRE: gl.constexpr, SAVE_HPRE_FP8: gl.constexpr,
    HPRE_IS_FP8: gl.constexpr, USE_RHT: gl.constexpr, USE_SR: gl.constexpr, USE_SR_COL: gl.constexpr,
    NEED_ROW: gl.constexpr, NEED_COL: gl.constexpr, TRACK_NEXT_AMAX: gl.constexpr, GROUP_M: gl.constexpr,
    USE_GPU_SEED: gl.constexpr = False,
):
    NUM_TILES = n_m_tiles * n_n_tiles
    N_HPRE_ST: gl.constexpr = 1 if (FUSE_MODE == 1 and SAVE_HPRE) else 0
    N_ROW_ST: gl.constexpr = 1 if NEED_ROW else 0
    N_COL_ST: gl.constexpr = 1 if NEED_COL else 0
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
    # Running per-thread block-amax in the native [128, 4] block layout (one max per block per call).
    cta_bm_max = gl.max(gl.reshape(gl.zeros([128, 64], gl.float32, sub64_lay), (128, 4, 16)), axis=2)
    tile_id = pid
    tile_iter = 0
    hpre_phase = 0
    if FUSE_MODE == 2 and tile_id < NUM_TILES:
        tm0, tn0 = _tile_coords(tile_id, n_m_tiles, n_n_tiles, GROUP_M)
        mbarrier.expect(hpre_bar, hpre_desc.nbytes_per_cta)
        tma.async_load(hpre_desc, [tm0 * 128, tn0 * 128], hpre_bar, hpre_smem)

    while tile_id < NUM_TILES:
        tile_m, tile_n = _tile_coords(tile_id, n_m_tiles, n_n_tiles, GROUP_M)
        m_off = tile_m * 128
        n_off = tile_n * 128

        acc_idx = tile_iter % NUM_ACC
        mbarrier.wait(acc_full_bars.index(acc_idx), (tile_iter // NUM_ACC) & 1)
        cur_acc = acc_tmem.index(acc_idx)
        # Store groups per tile, in issue order: [h_pre (fwd)], [q_row], [q_col]. Only the h_pre staging buffer is
        # rewritten before the row-pass end, so allow the younger q_row / q_col groups to stay in flight.
        if FUSE_MODE == 1 and SAVE_HPRE:
            tma.store_wait(N_ROW_ST + N_COL_ST)
        if FUSE_MODE == 2:
            mbarrier.wait(hpre_bar, hpre_phase)
            hpre_phase ^= 1

        r_loc = gl.arange(0, 128, layout=gl.SliceLayout(1, sub64_lay))
        m_valid = (m_off + r_loc) < M

        for c_half in gl.static_range(0, 128, 64):
            v64 = blackwell.mul2(cur_acc.slice(c_half, 64).load(sub64_lay), alpha)
            if c_half == 64:
                mbarrier.arrive(acc_empty_bars.index(acc_idx), count=1)
            if m_off + 128 > M:  # CTA-uniform: only the last M tile has padded rows
                v64 = gl.where(m_valid[:, None], v64, 0.0)

            if FUSE_MODE == 1:
                if SAVE_HPRE and (not SAVE_HPRE_FP8):
                    hpre_smem.slice(c_half, 64, dim=1).store(v64.to(gl.bfloat16))
                v64 = gl.maximum(v64, 0.0)
                if SAVE_HPRE and SAVE_HPRE_FP8:
                    hpre_smem.slice(c_half, 64, dim=1).store(v64.to(gl.float8e4nv))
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
                qr64, bm_r = _g13_quant_and_store_128x64(
                    act64, s_glob, inv_6_sglob,
                    base_seed_u32,
                    m_off.to(gl.uint32),
                    ((n_off + c_half) // 4).to(gl.uint32),
                    gl.to_tensor(N // 4).to(gl.uint32),
                    s_row_u32_ptr,
                    tile_m.to(gl.int64),
                    (tile_n * 2 + (c_half // 64)).to(gl.int64),
                    gl.to_tensor(N // 64).to(gl.int64),
                    USE_RHT=USE_RHT, USE_SR=USE_SR,
                )
                if TRACK_NEXT_AMAX:
                    cta_bm_max = gl.maximum(cta_bm_max, bm_r)
                if c_half == 0:
                    tma.store_wait(N_COL_ST)  # previous tile's q_row store has finished reading q_row_smem
                q_row_smem.slice(c_half // 4, 16, dim=1).store(qr64)
            if FUSE_MODE == 1 and c_half == 0:
                gl.barrier()

        gl.barrier()
        if FUSE_MODE == 2:
            next_tile_id = tile_id + n_progs
            if next_tile_id < NUM_TILES:
                ntm, ntn = _tile_coords(next_tile_id, n_m_tiles, n_n_tiles, GROUP_M)
                mbarrier.expect(hpre_bar, hpre_desc.nbytes_per_cta)
                tma.async_load(hpre_desc, [ntm * 128, ntn * 128], hpre_bar, hpre_smem)
        if FUSE_MODE == 1 and SAVE_HPRE:
            fence_async_shared()
            tma.async_store(hpre_desc, [m_off, n_off], hpre_smem)
        if NEED_ROW:
            fence_async_shared()
            tma.async_store(q_row_desc, [m_off, n_off // 4], q_row_smem)

        if NEED_COL:
            for c_half in gl.static_range(0, 128, 64):
                act_t64 = tr_smem.permute((1, 0)).slice(c_half, 64, dim=1).load(sub64_lay).to(gl.float32)
                qc64, bm_c = _g13_quant_and_store_128x64(
                    act_t64, s_glob, inv_6_sglob,
                    col_seed_u32,
                    n_off.to(gl.uint32),
                    ((m_off + c_half) // 4).to(gl.uint32),
                    gl.to_tensor(M_pad // 4).to(gl.uint32),
                    s_col_u32_ptr,
                    tile_n.to(gl.int64),
                    (tile_m * 2 + (c_half // 64)).to(gl.int64),
                    gl.to_tensor(M_pad // 64).to(gl.int64),
                    USE_RHT=USE_RHT, USE_SR=USE_SR_COL,
                )
                if TRACK_NEXT_AMAX:
                    cta_bm_max = gl.maximum(cta_bm_max, bm_c)
                if c_half == 0:
                    tma.store_wait(N_HPRE_ST + N_ROW_ST)  # previous tile's q_col store done (this tile's are younger)
                q_col_smem.slice(c_half // 4, 16, dim=1).store(qc64)
            gl.barrier()
            fence_async_shared()
            tma.async_store(q_col_desc, [n_off, m_off // 4], q_col_smem)

        tile_iter += 1
        tile_id += n_progs

    tma.store_wait(0)
    if TRACK_NEXT_AMAX and FUSE_MODE != 0:
        cta_max = gl.max(gl.max(cta_bm_max, axis=1), axis=0)
        safe_max = gl.where((cta_max - cta_max) == 0.0, cta_max, 0.0)
        max_i32 = gl.cast(safe_max, gl.int32, bitcast=True)
        cur_i32 = gl.load(next_amax_i32_ptr)
        gl.atomic_max(next_amax_i32_ptr, max_i32, mask=max_i32 > cur_i32)


@gluon.jit
def _nvfp4_fc1_g13_kernel(
    a_desc, b_desc, sa_desc, sb_desc, sa_g_ptr, sb_g_ptr,
    hpre_desc, q_row_desc, s_row_u32_ptr, q_col_desc, s_col_u32_ptr,
    amax_i32_ptr, next_amax_i32_ptr, s_out_g_ptr,
    M, M_pad, N, n_m_tiles, n_n_tiles, sr_seed, scale_mult,
    K_ITERS: gl.constexpr, BK: gl.constexpr, NUM_STAGES: gl.constexpr, FUSE_MODE: gl.constexpr,
    SAVE_HPRE: gl.constexpr, SAVE_HPRE_FP8: gl.constexpr, HPRE_IS_FP8: gl.constexpr, USE_RHT: gl.constexpr,
    USE_SR: gl.constexpr, NEED_ROW: gl.constexpr, NEED_COL: gl.constexpr, TRACK_NEXT_AMAX: gl.constexpr,
    GROUP_M: gl.constexpr = 8, USE_SR_COL: gl.constexpr = False, MMA_REGS: gl.constexpr = 48,
    sr_seed_ptr=None, USE_GPU_SEED: gl.constexpr = False,
):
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
    free_bars = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], mbarrier.MBarrierLayout())
    for s in gl.static_range(NUM_STAGES):
        mbarrier.init(load_bars.index(s), count=1)
        mbarrier.init(free_bars.index(s), count=1)
    acc_full = gl.allocate_shared_memory(gl.int64, [NUM_ACC, 1], mbarrier.MBarrierLayout())
    acc_empty = gl.allocate_shared_memory(gl.int64, [NUM_ACC, 1], mbarrier.MBarrierLayout())
    for a in gl.static_range(NUM_ACC):
        mbarrier.init(acc_full.index(a), count=1)
        mbarrier.init(acc_empty.index(a), count=1)
    hpre_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(hpre_bar, count=1)

    acc_tmem = allocate_tensor_memory(gl.float32, [NUM_ACC, 128, 128], TensorMemoryLayout([128, 128], col_stride=1))
    sa_tmem = allocate_tensor_memory(gl.float8e4nv, [128, NUM_STAGES * BK_SCALES], TensorMemoryScalesLayout())
    sb_tmem = allocate_tensor_memory(gl.float8e4nv, [128, NUM_STAGES * BK_SCALES], TensorMemoryScalesLayout())

    seed_ptr_arg = sr_seed_ptr if USE_GPU_SEED else amax_i32_ptr
    gl.warp_specialize(
        [
            (_g13_epilogue, (
                hpre_desc, q_row_desc, s_row_u32_ptr, q_col_desc, s_col_u32_ptr,
                hpre_smem, q_row_smem, tr_smem, q_col_smem,
                acc_tmem, acc_full, acc_empty, hpre_bar,
                sa_g_ptr, sb_g_ptr, amax_i32_ptr, next_amax_i32_ptr, s_out_g_ptr, seed_ptr_arg,
                M, M_pad, N, n_m_tiles, n_n_tiles, sr_seed, scale_mult,
                NUM_ACC, FUSE_MODE, SAVE_HPRE, SAVE_HPRE_FP8, HPRE_IS_FP8, USE_RHT, USE_SR, USE_SR_COL,
                NEED_ROW, NEED_COL, TRACK_NEXT_AMAX, GROUP_M, USE_GPU_SEED,
            )),
            (_g13_producer, (a_desc, b_desc, sa_desc, sb_desc, a_smem, b_smem, sa_smem, sb_smem, load_bars, free_bars,
                            n_m_tiles, n_n_tiles, K_ITERS, BK, NUM_STAGES, GROUP_M)),
            (_g13_mma, (a_smem, b_smem, sa_smem, sb_smem, acc_tmem, sa_tmem, sb_tmem, load_bars, free_bars, acc_full,
                       acc_empty, n_m_tiles, n_n_tiles, K_ITERS, BK, NUM_STAGES, NUM_ACC)),
        ],
        worker_num_warps=[1, 1],
        worker_num_regs=[24, MMA_REGS],
    )


# =============================================================================
# Host wrappers (drop-in signatures)
# =============================================================================

_SM_COUNT_CACHE: dict[int, int] = {}
_LAY_CACHE: dict[tuple[int, bool], tuple[Any, Any, Any, Any]] = {}
LAST_COMPILED: dict[str, Any] = {}
CFG = dict(BK=256, NUM_STAGES=4, GROUP_M=8, MMA_REGS=48, num_warps=8)


def _get_sm_count(device: torch.device) -> int:
    idx = 0 if device.index is None else int(device.index)
    val = _SM_COUNT_CACHE.get(idx)
    if val is None:
        val = int(torch.cuda.get_device_properties(device).multi_processor_count)
        _SM_COUNT_CACHE[idx] = val
    return val


def _get_layouts(BK: int, hpre_is_fp8: bool):
    key = (int(BK), bool(hpre_is_fp8))
    lays = _LAY_CACHE.get(key)
    if lays is None:
        lays = (
            gl.NVMMASharedLayout.get_default_for([128, BK // 2], gl.uint8),
            gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=4),
            gl.NVMMASharedLayout.get_default_for([128, 128], gl.float8e4nv if hpre_is_fp8 else gl.bfloat16),
            gl.NVMMASharedLayout.get_default_for([128, 32], gl.uint16),
        )
        _LAY_CACHE[key] = lays
    return lays


def _select_bk_stages(K: int, bk_override, num_stages_override):
    K = int(K)
    if K <= 0 or (K % 128) != 0:
        raise ValueError(f"Gluon NVFP4 requires positive K divisible by 128, got K={K}")
    if K % 256 == 0:
        BK, NS = int(CFG["BK"]), int(CFG["NUM_STAGES"])
        if K % BK != 0:
            BK, NS = 256, 4
    else:
        BK, NS = 128, 4
    if bk_override is not None:
        BK = int(bk_override)
        if BK not in (128, 256) or BK > K or (K % BK) != 0:
            raise ValueError(
                f"Gluon NVFP4 requires bk_override in (128, 256) with 0 < BK <= K and K % BK == 0; "
                f"got K={K}, bk_override={bk_override!r}"
            )
    if num_stages_override is not None:
        NS = int(num_stages_override)
        if NS < 1:
            raise ValueError(f"Gluon NVFP4 requires num_stages_override >= 1, got {num_stages_override!r}")
    k_iters = K // BK
    NS = max(1, min(NS, k_iters))
    while k_iters % NS or (NS & (NS - 1)):  # stage loop is unrolled per wave; TMEM scale slots need pow2 columns
        NS -= 1
    if NS == k_iters and NS > 2:  # single-wave 4-stage ring (K = 1024) spills 536-560 B in the MMA warp -> 2 stages
        NS = 2
    return BK, NS


def g13_nvfp4_gluon_w1_relu2_quant_fwd(
    x_row, sx_row, sx_g, w1_row, sw1_row, sw1_g, amax_ring, *,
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
):
    dev = x_row.device
    M_pad, K_half = x_row.shape
    N, K_half_w = w1_row.shape
    K = K_half * 2
    BK, NUM_STAGES = _select_bk_stages(K, bk_override, num_stages_override)
    if not (K_half == K_half_w and (M_pad % 64 == 0 or not need_col) and N % 128 == 0):
        raise ValueError(f"Invalid shapes for g13_nvfp4_gluon_w1_relu2_quant_fwd: M_pad={M_pad}, N={N}, K={K}")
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
    lay_fp4, lay_sc, lay_hpre, lay_q = _get_layouts(BK, bool(save_hpre_fp8))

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
            eff_seed = r_seed if sr_col_on else 0
            if r_gpu_snap is not None:
                sr_seed_override = r_gpu_snap
            if r_amax_snap is not None:
                amax_override = r_amax_snap
            eff_track_next = False
        else:
            if gpu_sr_on and advance_gpu_seed and (sr_seed_override is None) and (not recomputing):
                _advance_gpu_sr_seed(dev)
            eff_seed = (_next_sr_seed() if sr_seed is None else int(sr_seed)) if sr_col_on else 0
            if recomputing:
                eff_track_next = False
            elif ckpt_pass1:
                eff_seed_src = (
                    sr_seed_override
                    if sr_seed_override is not None
                    else (_get_gpu_sr_seed_buf(dev) if (gpu_sr_on and dev.type == "cuda") else None)
                )
                gpu_snap = eff_seed_src.detach().clone() if (gpu_sr_on and eff_seed_src is not None) else None
                eff_amax_src = amax_override if amax_override is not None else amax_ring[SITE_A, 4:5]
                amax_snap = eff_amax_src.detach().clone()
                _ckpt_record("gluon_w1_direct", (eff_seed, gpu_snap, amax_snap))
    else:
        if gpu_sr_on and advance_gpu_seed and (sr_seed_override is None) and (not recomputing):
            _advance_gpu_sr_seed(dev)
        eff_seed = (_next_sr_seed() if sr_seed is None else int(sr_seed)) if sr_col_on else 0
    amax_active = amax_override if amax_override is not None else amax_ring[SITE_A, 4:5]
    sr_seed_buf = sr_seed_override if sr_seed_override is not None else (_get_gpu_sr_seed_buf(dev) if gpu_sr_on else amax_active)

    ck = _nvfp4_fc1_g13_kernel[(n_ctas,)](
        a_desc, b_desc, sa_desc, sb_desc, sx_g.view(-1), sw1_g.view(-1),
        hpre_desc, q_row_desc, sa_row.view(torch.uint32).view(-1),
        q_col_desc, sa_col.view(torch.uint32).view(-1),
        amax_active, amax_next, sa_g,
        int(M), int(M_pad), int(N), int(n_m_tiles), int(n_n_tiles),
        int(eff_seed), float(headroom / NVFP4_MAX_PRODUCT),
        K_ITERS=K_ITERS, BK=BK, NUM_STAGES=NUM_STAGES,
        FUSE_MODE=1, SAVE_HPRE=bool(save_hpre), SAVE_HPRE_FP8=bool(save_hpre_fp8), HPRE_IS_FP8=False,
        USE_RHT=bool(use_rht), USE_SR=False, USE_SR_COL=sr_col_on, NEED_ROW=bool(need_row), NEED_COL=bool(need_col),
        TRACK_NEXT_AMAX=eff_track_next, GROUP_M=int(CFG["GROUP_M"]), MMA_REGS=int(CFG["MMA_REGS"]),
        sr_seed_ptr=sr_seed_buf, USE_GPU_SEED=gpu_sr_on,
        num_warps=int(CFG["num_warps"]),
    )
    _record(("nvfp4_fwd", getattr(ck, "hash", id(ck))), ck)
    LAST_COMPILED["fwd"] = ck

    if save_hpre:
        h_pre = h_pre_pad if (return_padded_hpre or M_pad == M) else h_pre_pad.narrow(0, 0, M)
    else:
        h_pre = x_row.new_empty((0,), dtype=hpre_dt)
    a_row = a_row_u16.view(torch.uint8).view(torch.float4_e2m1fn_x2)
    a_col_t = a_col_u16.view(torch.uint8).view(torch.float4_e2m1fn_x2) if need_col else x_row.new_empty((0,))
    sa_col_out = sa_col if need_col else sx_row.new_empty((0,))
    return h_pre, a_row, sa_row, a_col_t, sa_col_out, sa_g


def g13_nvfp4_gluon_da_drelu2_quant_bwd(
    dy_row, sdy_row, sdy_g, w2_col_t, sw2_col, sw2_g, h_pre_pad, amax_ring, *,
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
):
    dev = dy_row.device
    M_pad, K_half = dy_row.shape
    N_ff, K_half_w = w2_col_t.shape
    K = K_half * 2
    BK, NUM_STAGES = _select_bk_stages(K, bk_override, num_stages_override)
    if not (K_half == K_half_w and M_pad % 64 == 0 and N_ff % 128 == 0):
        raise ValueError(f"Invalid shapes for g13_nvfp4_gluon_da_drelu2_quant_bwd: M_pad={M_pad}, N_ff={N_ff}, K={K}")
    K_ITERS = K // BK

    if h_pre_pad.shape[0] != M_pad:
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
    lay_fp4, lay_sc, lay_hpre, lay_q = _get_layouts(BK, bool(hpre_is_fp8))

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

    ck = _nvfp4_fc1_g13_kernel[(n_ctas,)](
        a_desc, b_desc, sa_desc, sb_desc, sdy_g.view(-1), sw2_g.view(-1),
        hpre_desc, q_row_desc, sdh_row.view(torch.uint32).view(-1),
        q_col_desc, sdh_col.view(torch.uint32).view(-1),
        amax_active, amax_next, sdh_g,
        int(M), int(M_pad), int(N_ff), int(n_m_tiles), int(n_n_tiles),
        int(eff_seed), float(headroom / NVFP4_MAX_PRODUCT),
        K_ITERS=K_ITERS, BK=BK, NUM_STAGES=NUM_STAGES,
        FUSE_MODE=2, SAVE_HPRE=False, SAVE_HPRE_FP8=False, HPRE_IS_FP8=bool(hpre_is_fp8),
        USE_RHT=bool(use_rht), USE_SR=bool(use_sr), USE_SR_COL=bool(use_sr), NEED_ROW=bool(need_row),
        NEED_COL=bool(need_col), TRACK_NEXT_AMAX=bool(track_next_amax), GROUP_M=int(CFG["GROUP_M"]), MMA_REGS=int(CFG["MMA_REGS"]),
        sr_seed_ptr=sr_seed_buf, USE_GPU_SEED=gpu_sr_on,
        num_warps=int(CFG["num_warps"]),
    )
    _record(("nvfp4_bwd", getattr(ck, "hash", id(ck))), ck)
    LAST_COMPILED["bwd"] = ck

    dh_row = dh_row_u16.view(torch.uint8).view(torch.float4_e2m1fn_x2) if need_row else dy_row.new_empty((0,))
    sdh_row_out = sdh_row if need_row else sdy_row.new_empty((0,))
    dh_col_t = dh_col_u16.view(torch.uint8).view(torch.float4_e2m1fn_x2) if need_col else dy_row.new_empty((0,))
    sdh_col_out = sdh_col if need_col else sdy_row.new_empty((0,))
    return dh_row, sdh_row_out, dh_col_t, sdh_col_out, sdh_g



# =============================================================================
# G13-B patcher (process-wide module-attribute swap, refcounted, buried-safe)
# =============================================================================

_COMPILED: dict[Any, Any] = {}
G13_STATS: dict[str, int] = {}


def get_g13_compiled_kernels() -> dict[Any, Any]:
    return dict(_COMPILED)


def _record(key: Any, ck: Any) -> None:
    if ck is not None and key not in _COMPILED and not torch.cuda.is_current_stream_capturing():
        _COMPILED[key] = ck


def _stat(name: str) -> None:
    G13_STATS[name] = G13_STATS.get(name, 0) + 1


_LOCK = threading.Lock()
_NV_NAMES = ("nvfp4_gluon_w1_relu2_quant_fwd", "nvfp4_gluon_da_drelu2_quant_bwd")
_STATE: dict[str, Any] = {"nvfp4": {"refs": 0, "orig": {}, "active": False}}


def _nv_fwd_dropin(*args: Any, **kw: Any):
    st = _STATE["nvfp4"]
    if st["active"]:
        _stat("nvfp4_fwd")
        return g13_nvfp4_gluon_w1_relu2_quant_fwd(*args, **kw)
    _stat("nvfp4_fwd_passthrough")
    return st["orig"]["nvfp4_gluon_w1_relu2_quant_fwd"](*args, **kw)


def _nv_bwd_dropin(*args: Any, **kw: Any):
    st = _STATE["nvfp4"]
    if st["active"]:
        _stat("nvfp4_bwd")
        return g13_nvfp4_gluon_da_drelu2_quant_bwd(*args, **kw)
    _stat("nvfp4_bwd_passthrough")
    return st["orig"]["nvfp4_gluon_da_drelu2_quant_bwd"](*args, **kw)


# Callers probe the installed function's signature (e.g. `nvfp4_mlp._gluon_sr_col_kw` passes `use_sr_col` only if
# `inspect.signature(fn)` exposes it): the drop-ins must advertise the exact wrapper signature, or the caller would
# silently drop kwargs (fwd column SR) -- a semantic change caught by the 400M parity control.
_nv_fwd_dropin.__signature__ = inspect.signature(g13_nvfp4_gluon_w1_relu2_quant_fwd)
_nv_bwd_dropin.__signature__ = inspect.signature(g13_nvfp4_gluon_da_drelu2_quant_bwd)
_DROPINS = {"nvfp4_gluon_w1_relu2_quant_fwd": _nv_fwd_dropin, "nvfp4_gluon_da_drelu2_quant_bwd": _nv_bwd_dropin}


def install_g13_kernel_opts(model: Any = None, *, nvfp4_fc1: bool = True) -> dict[str, Any]:
    """Swap the two NVFP4 fused-fc1 wrappers of `second_opt.vos.nvfp4_mlp_gluon_sm103` for the G13-B kernels.
    Buried-safe: if a later wrapper still delegates to our drop-in at uninstall time, the drop-in stays in its chain as
    a pass-through to the recorded originals and re-install re-activates it in place."""
    from second_opt.vos import nvfp4_mlp_gluon_sm103 as nvg

    rep: dict[str, Any] = {}
    with _LOCK:
        st = _STATE["nvfp4"]
        if nvfp4_fc1:
            if st["refs"] == 0:
                for name in _NV_NAMES:
                    cur = getattr(nvg, name)
                    if cur is _DROPINS[name]:
                        continue
                    if name not in st["orig"] or cur is st["orig"][name]:
                        st["orig"][name] = cur
                        setattr(nvg, name, _DROPINS[name])
                    # else: buried (a later wrapper delegating to our drop-in): re-activate in place
                st["active"] = True
            st["refs"] += 1
            rep["nvfp4_fc1"] = {"refs": st["refs"], "cfg": dict(CFG)}
    return rep


def uninstall_g13_kernel_opts(model: Any = None) -> dict[str, Any]:
    from second_opt.vos import nvfp4_mlp_gluon_sm103 as nvg

    rep: dict[str, Any] = {}
    with _LOCK:
        st = _STATE["nvfp4"]
        if st["refs"] == 0:
            return {"nvfp4_fc1": {"refs": 0}}
        st["refs"] -= 1
        if st["refs"] == 0:
            st["active"] = False
            restored, buried = 0, 0
            for name in _NV_NAMES:
                if getattr(nvg, name) is _DROPINS[name]:
                    setattr(nvg, name, st["orig"].pop(name))
                    restored += 1
                else:
                    buried += 1
            rep["nvfp4_fc1"] = {"refs": 0, "restored": restored, "buried": buried}
        else:
            rep["nvfp4_fc1"] = {"refs": st["refs"]}
    return rep


__all__ = [
    "CFG",
    "G13_STATS",
    "g13_nvfp4_gluon_da_drelu2_quant_bwd",
    "g13_nvfp4_gluon_w1_relu2_quant_fwd",
    "get_g13_compiled_kernels",
    "install_g13_kernel_opts",
    "uninstall_g13_kernel_opts",
]
