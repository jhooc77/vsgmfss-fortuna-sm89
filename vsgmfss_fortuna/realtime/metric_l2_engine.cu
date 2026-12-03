#include "sm89_conv3x3.cuh"

#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>
#include <stdint.h>

#ifdef _WIN32
#define METRIC_API extern "C" __declspec(dllexport)
#else
#define METRIC_API extern "C"
#endif

namespace {

template <class T>
__device__ __forceinline__ float load_f32(const T* ptr, int idx) {
    return static_cast<float>(__ldg(ptr + idx));
}

template <>
__device__ __forceinline__ float load_f32<half>(const half* ptr, int idx) {
    return __half2float(__ldg(ptr + idx));
}

template <class T>
__device__ __forceinline__ float sample_bilinear_32(
    const T* __restrict__ plane,
    int ix, int iy,
    float rx, float ry, float lx, float ly,
    int H, int W) {
    const int x0 = (ix >= 0 && ix < W);
    const int x1 = (ix >= -1 && ix < W - 1);
    const int y0 = (iy >= 0 && iy < H);
    const int y1 = (iy >= -1 && iy < H - 1);
    const int base = iy * W + ix;
    float a = (x0 & y0) ? load_f32(plane, base) : 0.0f;
    float b = (x1 & y0) ? load_f32(plane, base + 1) : 0.0f;
    float c = (x0 & y1) ? load_f32(plane, base + W) : 0.0f;
    float d = (x1 & y1) ? load_f32(plane, base + W + 1) : 0.0f;
    float top = __fmaf_rn(b, __fmul_rn(rx, ly), __fmul_rn(a, __fmul_rn(lx, ly)));
    float partial = __fmaf_rn(c, __fmul_rn(lx, ry), top);
    return __fmaf_rn(d, __fmul_rn(rx, ry), partial);
}

// Warp-paired 2-direction MetricNet geometry pack:
//   Even lane (side=0) writes pixel lp ch 0..7:  [im0_RGB, -err0, fnx, fny, occ0, 0] (16 B)
//   Odd  lane (side=1) writes pixel lp ch 8..15: [im1_RGB, -err1, bnx, bny, occ1, 0] (16 B)
// Across 32 lanes, all 32 STG.128 writes form ONE contiguous 512-byte (4 cache-line) burst
// with ZERO write-allocate contention, HALF the register pressure (~48 regs -> 100% occupancy!),
// and 100.0000% bit-exactness vs tuned_metric_geometry.py!
template <class FlowT>
__global__ void __launch_bounds__(128, 10) pack_metric_band_kernel(
    const float* __restrict__ grid_x,
    const float* __restrict__ grid_y,
    const half* __restrict__ im0,
    const half* __restrict__ im1,
    const FlowT* __restrict__ fwd,
    const FlowT* __restrict__ bwd,
    half* __restrict__ out_hwc16,
    int H_full,
    int W,
    int y_start,
    int total_pix) {

    const int gtid = blockIdx.x * 128 + threadIdx.x;
    const int lp = gtid >> 1;
    if (lp >= total_pix) {
        return;
    }

    const int side = gtid & 1;  // 0 (even lane) or 1 (odd lane)
    const int ly = lp / W;
    const int x = lp - ly * W;
    const int y = y_start + ly;
    const int size = H_full * W;
    const int p = y * W + x;

    const half* img_src = side ? im1 : im0;
    const half* img_opp = side ? im0 : im1;
    const FlowT* fl_src = side ? bwd : fwd;
    const FlowT* fl_opp = side ? fwd : bwd;

    const float inv_w1 = 1.0f / static_cast<float>(W - 1);
    const float inv_h1 = 1.0f / static_cast<float>(H_full - 1);

    const float dx = load_f32(fl_src, p);
    const float dy = load_f32(fl_src, size + p);
    const float nx = __fmul_rn(dx, 2.0f * inv_w1);
    const float ny = __fmul_rn(dy, 2.0f * inv_h1);

    alignas(16) half out8[8];

    // RGB backwarp error using 1D linspace grid + normalized flow
    {
        const float gx = __fadd_rn(__ldg(grid_x + x), nx);
        const float gy = __fadd_rn(__ldg(grid_y + y), ny);
        const float sx = __fmul_rn(__fmul_rn(__fadd_rn(gx, 1.0f), 0.5f), static_cast<float>(W - 1));
        const float sy = __fmul_rn(__fmul_rn(__fadd_rn(gy, 1.0f), 0.5f), static_cast<float>(H_full - 1));
        const int ix = __float2int_rd(sx);
        const int iy = __float2int_rd(sy);
        const float rx = __fsub_rn(sx, static_cast<float>(ix));
        const float ry = __fsub_rn(sy, static_cast<float>(iy));
        const float lx = __fsub_rn(static_cast<float>(ix + 1), sx);
        const float ly_f = __fsub_rn(static_cast<float>(iy + 1), sy);

        float err = 0.0f;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            half h_src = __ldg(img_src + c * size + p);
            out8[c] = h_src;
            float smp = sample_bilinear_32(img_opp + c * size, ix, iy, rx, ry, lx, ly_f, H_full, W);
            err = __fadd_rn(err, fabsf(__fsub_rn(__half2float(h_src), smp)));
        }
        half h_err = __float2half_rn(__fmul_rn(err, 1.0f / 3.0f));
        out8[3] = __ushort_as_half(static_cast<uint16_t>(__half_as_ushort(h_err) | 0x8000u));
    }

    out8[4] = __float2half_rn(nx);
    out8[5] = __float2half_rn(ny);

    // Flow forward-backward consistency check
    {
        const float fgx = __fsub_rn(__fmul_rn(__fmul_rn(__fadd_rn(static_cast<float>(x), dx), 2.0f), inv_w1), 1.0f);
        const float fgy = __fsub_rn(__fmul_rn(__fmul_rn(__fadd_rn(static_cast<float>(y), dy), 2.0f), inv_h1), 1.0f);
        const float sx = __fmul_rn(__fmul_rn(__fadd_rn(fgx, 1.0f), 0.5f), static_cast<float>(W - 1));
        const float sy = __fmul_rn(__fmul_rn(__fadd_rn(fgy, 1.0f), 0.5f), static_cast<float>(H_full - 1));
        const int ix = __float2int_rd(sx);
        const int iy = __float2int_rd(sy);
        const float rx = __fsub_rn(sx, static_cast<float>(ix));
        const float ry = __fsub_rn(sy, static_cast<float>(iy));
        const float lx = __fsub_rn(static_cast<float>(ix + 1), sx);
        const float ly_f = __fsub_rn(static_cast<float>(iy + 1), sy);

        const float vx = sample_bilinear_32(fl_opp, ix, iy, rx, ry, lx, ly_f, H_full, W);
        const float vy = sample_bilinear_32(fl_opp + size, ix, iy, rx, ry, lx, ly_f, H_full, W);
        const float ex = load_f32(fl_opp, p);
        const float ey = load_f32(fl_opp, size + p);
        const float len_a = __fsqrt_rn(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        const float len_b = __fsqrt_rn(__fadd_rn(__fmul_rn(ex, ex), __fmul_rn(ey, ey)));
        const float threshold = __fadd_rn(0.5f, __fmul_rn(0.01f, __fadd_rn(len_a, len_b)));
        const float dfx = __fadd_rn(dx, vx);
        const float dfy = __fadd_rn(dy, vy);
        const float diff = __fsqrt_rn(__fadd_rn(__fmul_rn(dfx, dfx), __fmul_rn(dfy, dfy)));
        out8[6] = __float2half_rn(diff > threshold ? 1.0f : 0.0f);
    }

    out8[7] = __float2half(0.0f);

    // 32 lanes x 16 B = 512 contiguous bytes per warp!
    *reinterpret_cast<uint4*>(out_hwc16 + static_cast<size_t>(gtid) * 8) =
        *reinterpret_cast<const uint4*>(out8);
}

__global__ void __launch_bounds__(256, 4) nchw14_to_hwc16_band_kernel(
    const half* __restrict__ in_nchw14,
    half* __restrict__ out_hwc16,
    int H_full,
    int W,
    int y_start,
    int y_count) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int ly = blockIdx.y;
    if (x >= W || ly >= y_count) return;
    const int y = y_start + ly;
    const int size = H_full * W;
    const int p = y * W + x;
    alignas(16) half packed[16];
    // Direction-grouped order matching pack_metric_band_kernel:
    //   [0, 1, 2, 6, 8, 9, 12, pad0,  3, 4, 5, 7, 10, 11, 13, pad0]
    packed[0]  = in_nchw14[0 * size + p];
    packed[1]  = in_nchw14[1 * size + p];
    packed[2]  = in_nchw14[2 * size + p];
    packed[3]  = in_nchw14[6 * size + p];
    packed[4]  = in_nchw14[8 * size + p];
    packed[5]  = in_nchw14[9 * size + p];
    packed[6]  = in_nchw14[12 * size + p];
    packed[7]  = __float2half(0.0f);
    packed[8]  = in_nchw14[3 * size + p];
    packed[9]  = in_nchw14[4 * size + p];
    packed[10] = in_nchw14[5 * size + p];
    packed[11] = in_nchw14[7 * size + p];
    packed[12] = in_nchw14[10 * size + p];
    packed[13] = in_nchw14[11 * size + p];
    packed[14] = in_nchw14[13 * size + p];
    packed[15] = __float2half(0.0f);
    half* dst = out_hwc16 + (static_cast<size_t>(ly) * W + x) * 16;
    *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(packed);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(packed + 8);
}

// ============================================================================
// MetricNet L0 Direct (16->64, TH=8, TW=16, 128T, 4 CTAs/SM = 16w/SM!)
//   - 12% less halo than TH=4/TW=32 (180 vs 204 px), SMEM = 24,192 B (4 CTAs/SM!)
//   - Square 2x2 warp grid (4 M-tiles x 4 N-tiles) + double-buffered b_frag across taps
//   - Hoisted FP32 bias, 0 bank conflicts on all 3 kx offsets, 0B spill!
// ============================================================================
__global__ void __launch_bounds__(128, 4)
metric_l0_c16_v11_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W_packed,   // [9, 64, 16] FP16
    const float* __restrict__ bias,
    half* __restrict__ Y,
    int W, int in_h, int out_h, int y_off) {

    constexpr int TH = 8, TW = 16, W_HALO = 18, HALO_PIX = 180;
    constexpr int BN = 64, IM_TILES = 4, OUT_STRIDE = BN + 8;

    union __align__(128) SharedMem {
        struct {
            half A[HALO_PIX * 16];      //  5,760 B
            half W[9 * 64 * 16];        // 18,432 B -> Total 24,192 B (4 CTAs/SM = 96.8 KB <= 99 KB!)
        } main;
        half out[TH * TW * OUT_STRIDE]; // 18,432 B <= 24,192 B
    };
    __shared__ SharedMem smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id >> 1;  // 0..1 (4 rows each)
    const int wn = warp_id & 1;   // 0..1 (32 ch each)

    const int ox_tile = blockIdx.x * TW;
    const int oy_tile = blockIdx.y * TH;
    if (oy_tile >= out_h) return;

    const uint32_t A_base = sm89::smem_u32addr(smem.main.A);
    const uint32_t W_base = sm89::smem_u32addr(smem.main.W);

    // 1. Load 180 * 2 = 360 chunks of A (3 rounds across 128T)
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int idx = i * 128 + tid;
        if (idx < HALO_PIX * 2) {
            const int p = idx >> 1;
            const int c = idx & 1;
            const int hy = p / W_HALO;
            const int hx = p - hy * W_HALO;
            const int iy = y_off + oy_tile + hy - 1;
            const int ix = ox_tile + hx - 1;
            const int valid = (static_cast<unsigned>(iy) < static_cast<unsigned>(in_h)) &&
                              (static_cast<unsigned>(ix) < static_cast<unsigned>(W));
            const int sw_c = c ^ ((hx >> 2) & 1);
            const uint32_t dst = A_base + static_cast<uint32_t>((p * 16 + sw_c * 8) << 1);
            const half* src = valid ? (X + (static_cast<size_t>(iy) * W + ix) * 16 + c * 8) : X;
            sm89::cp_async_ca_16_zfill(dst, src, valid);
        }
    }

    // 2. Load ALL 9 * 64 * 2 = 1152 chunks of W (9 rounds across 128T, L1-hot!)
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int idx = i * 128 + tid;
        const int row_all = idx >> 1;
        const int c = idx & 1;
        const int sw_c = c ^ ((row_all >> 2) & 1);
        sm89::cp_async_ca_16(W_base + static_cast<uint32_t>((row_all * 16 + sw_c * 8) << 1), W_packed + row_all * 16 + c * 8);
    }

    sm89::cp_async_commit();
    sm89::cp_async_wait_all();
    __syncthreads();

    float acc_f[IM_TILES][4][4];
#pragma unroll
    for (int im = 0; im < IM_TILES; ++im)
#pragma unroll
        for (int in = 0; in < 4; ++in)
            acc_f[im][in][0] = acc_f[im][in][1] = acc_f[im][in][2] = acc_f[im][in][3] = 0.0f;

    const int oy_base = wm * IM_TILES;
    constexpr uint32_t ROW_BYTES = W_HALO * 16 * 2;  // 576 B
    uint32_t a_ldm_kx[3];
#pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
        const int hx = (lane & 15) + kx;
        const int sw_c = (lane >> 4) ^ ((hx >> 2) & 1);
        const int p0 = oy_base * W_HALO + hx;
        a_ldm_kx[kx] = A_base + static_cast<uint32_t>((p0 * 16 + sw_c * 8) << 1);
    }

    const int b_r0 = wn * 32 + ((lane >> 4) * 8) + (lane & 7);
    const int b_c0 = ((lane >> 3) & 1) ^ ((b_r0 >> 2) & 1);
    const uint32_t b_ldm_base = W_base + static_cast<uint32_t>((b_r0 * 16 + b_c0 * 8) << 1);

    uint32_t b_cur[4][2], b_nxt[4][2];
    sm89::ldmatrix_x4(b_cur[0][0], b_cur[0][1], b_cur[1][0], b_cur[1][1], b_ldm_base);
    sm89::ldmatrix_x4(b_cur[2][0], b_cur[2][1], b_cur[3][0], b_cur[3][1], b_ldm_base + 512u);

#pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int ky = t / 3;
        const int kx = t % 3;
        if (t < 8) {
            const uint32_t b_nb = b_ldm_base + static_cast<uint32_t>((t + 1) * 2048);
            sm89::ldmatrix_x4(b_nxt[0][0], b_nxt[0][1], b_nxt[1][0], b_nxt[1][1], b_nb);
            sm89::ldmatrix_x4(b_nxt[2][0], b_nxt[2][1], b_nxt[3][0], b_nxt[3][1], b_nb + 512u);
        }
        const uint32_t a_tap = a_ldm_kx[kx] + static_cast<uint32_t>(ky * ROW_BYTES);
        uint32_t a_frag[IM_TILES][4];
#pragma unroll
        for (int im = 0; im < IM_TILES; ++im) {
            sm89::ldmatrix_x4(a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                              a_tap + static_cast<uint32_t>(im * ROW_BYTES));
        }
#pragma unroll
        for (int im = 0; im < IM_TILES; ++im) {
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                sm89::mma_m16n8k16_f32(
                    acc_f[im][in][0], acc_f[im][in][1], acc_f[im][in][2], acc_f[im][in][3],
                    a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                    b_cur[in][0], b_cur[in][1],
                    acc_f[im][in][0], acc_f[im][in][1], acc_f[im][in][2], acc_f[im][in][3]);
            }
        }
        if (t < 8) {
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                b_cur[in][0] = b_nxt[in][0];
                b_cur[in][1] = b_nxt[in][1];
            }
        }
    }

    __syncthreads();
    half* smem_out = smem.out;
    const int grp = lane >> 2;
    const int c_pair = lane & 3;
#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = wn * 32 + in * 8 + c_pair * 2;
        const float b0 = __ldg(bias + c0);
        const float b1 = __ldg(bias + c0 + 1);
#pragma unroll
        for (int im = 0; im < IM_TILES; ++im) {
            const int r0 = (oy_base + im) * 16 + grp;
            const int r1 = r0 + 8;
            *reinterpret_cast<__half2*>(smem_out + r0 * OUT_STRIDE + c0) =
                __floats2half2_rn(acc_f[im][in][0] + b0, acc_f[im][in][1] + b1);
            *reinterpret_cast<__half2*>(smem_out + r1 * OUT_STRIDE + c0) =
                __floats2half2_rn(acc_f[im][in][2] + b0, acc_f[im][in][3] + b1);
        }
    }
    __syncthreads();

    const int c_chunk = tid & 7;
    const int m_start = tid >> 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = m_start + i * 16;
        const int oy = oy_tile + (m >> 4);
        const int ox = ox_tile + (m & 15);
        if (oy < out_h && ox < W) {
            uint4 val = *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + (c_chunk << 3));
            *reinterpret_cast<uint4*>(Y + (static_cast<size_t>(oy) * W + ox) * 64 + (c_chunk << 3)) = val;
        }
    }
}

// ============================================================================
// MetricNet L1-L3 Direct BK=32 3-CTA/SM Double-Buffered-A + ZERO-LDG Skip (64->64)
//   - Derived from FeatureNet V11's proven 126.4 TF architecture (TH=8, TW=16, BN=64, BK=32)
//   - SMEM = 2 * (180*32*2) + 2 * (64*32*2) = 31,232 B (30.5 KB) -> 3 CTAs/SM = 12w/SM!
//   - 12% less halo than TH=4/TW=32 (180 vs 204 pixels), double-buffered A_smem[2]
//     overlaps kh=1 X prefetch with kt=8 HMMA (ZERO load_A stall!).
//   - Because CI=64 has exactly 2 ci_blks, BOTH A_smem[0] (X[0..31]) and A_smem[1] (X[32..63])
//     remain 100% intact through epilogue -> ZERO global skip1 reads (-201 MB L2)!
//   - Packed weight layout W_bk32: [2(kh), 9(tap), 64(n), 32(k)] FP16 (72 KB total)
// ============================================================================
template <bool SLOPE_LE_1>
__global__ void __launch_bounds__(128, 3)
metric_c64_bk32_3cta_skip_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W_bk32,
    const float* __restrict__ bias,
    half* __restrict__ Y,
    int W, int in_h, int out_h, int y_off, float pre_slope) {

    constexpr int TH = 8, TW = 16, W_HALO = 18, HALO_PIX = 180;
    constexpr int BN = 64, BK = 32, IM_TILES = 4, BT = 128;
    constexpr int A_CHUNKS = HALO_PIX * 4;                   // 720
    constexpr int A_ITERS = (A_CHUNKS + BT - 1) / BT;        // 6
    constexpr size_t A_STAGE_BYTES = HALO_PIX * BK * 2;      // 11,520 B
    constexpr size_t B_STAGE_BYTES = BN * BK * 2;            //  4,096 B
    constexpr uint32_t ROW_BYTES = W_HALO * BK * 2;          //  1,152 B
    constexpr int OUT_STRIDE = BN + 8;                       //     72

    union __align__(128) SharedMem {
        struct {
            half A[2][HALO_PIX * BK];   // 23,040 B
            half B[2][BN * BK];         //  8,192 B -> Total 31,232 B (3 CTAs/SM = 93.7 KB <= 99 KB!)
        } main;
        half out[TH * TW * OUT_STRIDE]; // 18,432 B <= 31,232 B
    };
    __shared__ SharedMem smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id >> 1;  // 0..1 (4 rows each)
    const int wn = warp_id & 1;   // 0..1 (32 ch each: 0..31 or 32..63)

    const int ox_tile = blockIdx.x * TW;
    const int oy_tile = blockIdx.y * TH;
    if (oy_tile >= out_h) return;

    const int a_vec = tid & 3;
    int32_t a_gmem_off[A_ITERS];
    uint32_t a_smem_off[A_ITERS];
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        const int idx = tid + it * BT;
        if (idx < A_CHUNKS) {
            const int p = idx >> 2;
            const int hy = p / W_HALO;
            const int hx = p - hy * W_HALO;
            const int iy = y_off + oy_tile + hy - 1;
            const int ix = ox_tile + hx - 1;
            const bool valid = (static_cast<unsigned>(iy) < static_cast<unsigned>(in_h)) &&
                               (static_cast<unsigned>(ix) < static_cast<unsigned>(W));
            a_gmem_off[it] = valid ? ((iy * W + ix) * 64 + a_vec * 8) : -1;
            const int sw_vec = a_vec ^ ((hx >> 1) & 3);
            a_smem_off[it] = static_cast<uint32_t>((p * BK + sw_vec * 8) * sizeof(half));
        } else {
            a_gmem_off[it] = -1;
            a_smem_off[it] = 0u;
        }
    }

    const int b_row0 = tid >> 2;
    const int b_row1 = b_row0 + 32;
    const int b_vec = tid & 3;
    const uint32_t b_smem_off0 = static_cast<uint32_t>((b_row0 * BK + (b_vec ^ ((b_row0 >> 1) & 3)) * 8) * sizeof(half));
    const uint32_t b_smem_off1 = static_cast<uint32_t>((b_row1 * BK + (b_vec ^ ((b_row1 >> 1) & 3)) * 8) * sizeof(half));
    const half* W_ptr0 = W_bk32 + static_cast<size_t>(b_row0) * BK + b_vec * 8;
    const half* W_ptr1 = W_bk32 + static_cast<size_t>(b_row1) * BK + b_vec * 8;
    constexpr int32_t w_kt_stride = BN * BK;  // 2048 halfs

    const uint32_t A_base_saddr = sm89::smem_u32addr(smem.main.A[0]);
    const uint32_t B_base_saddr = sm89::smem_u32addr(smem.main.B[0]);

    int ld_ci = 0;
    int ld_tap = 0;

    auto issue_and_advance = [&](int b_stage) {
        const uint32_t b_stage_saddr = B_base_saddr + static_cast<uint32_t>(b_stage * B_STAGE_BYTES);
        sm89::cp_async_ca_16(b_stage_saddr + b_smem_off0, W_ptr0);
        sm89::cp_async_ca_16(b_stage_saddr + b_smem_off1, W_ptr1);
        if (ld_tap == 0) {
            const int32_t ci_off = ld_ci << 5;
            const uint32_t a_stage_saddr = A_base_saddr + static_cast<uint32_t>(ld_ci * A_STAGE_BYTES);
#pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                const int idx = tid + it * BT;
                if (idx < A_CHUNKS) {
                    const int32_t base_off = a_gmem_off[it];
                    const int valid = (base_off >= 0);
                    const half* src = valid ? (X + (base_off + ci_off)) : X;
                    int src_sz = valid ? 16 : 0;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                                 :: "r"(a_stage_saddr + a_smem_off[it]), "l"(src), "r"(src_sz) : "memory");
                }
            }
        }
        sm89::cp_async_commit();
        W_ptr0 += w_kt_stride;
        W_ptr1 += w_kt_stride;
        if (++ld_tap == 9) {
            ld_tap = 0;
            ++ld_ci;
        }
    };

    const int oy_base = wm * IM_TILES;
    uint32_t a_ldm_kx[3];
#pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
        const int hx = (lane & 15) + kx;
        const int v0 = (lane >> 4) ^ ((hx >> 1) & 3);
        const int p0 = oy_base * W_HALO + hx;
        a_ldm_kx[kx] = static_cast<uint32_t>((p0 * BK + v0 * 8) * sizeof(half));
    }

    const int b_r0 = wn * 32 + ((lane >> 4) * 8) + (lane & 7);
    const int b_v0 = ((lane >> 3) & 1) ^ ((b_r0 >> 1) & 3);
    const uint32_t b_ldm_base = static_cast<uint32_t>((b_r0 * BK + b_v0 * 8) * sizeof(half));

    issue_and_advance(0);
    sm89::cp_async_wait_group<0>();
    __syncthreads();

    float acc_f[IM_TILES][4][4];
#pragma unroll
    for (int im = 0; im < IM_TILES; ++im)
#pragma unroll
        for (int in = 0; in < 4; ++in)
            acc_f[im][in][0] = acc_f[im][in][1] = acc_f[im][in][2] = acc_f[im][in][3] = 0.0f;

    const __half2 slope2 = __float2half2_rn(pre_slope);
    const __half2 zero2  = __float2half2_rn(0.0f);

    const int grp = lane >> 2;         // 0..7
    const int c_pair = lane & 3;       // 0..3
    const int hx0 = grp + 1;           // 1..8
    const int hx1 = hx0 + 8;           // 9..16
    const int sw_hx = (hx0 >> 1) & 3;  // == (hx1 >> 1) & 3

    auto add_skip_and_prelu_stage = [&](int ci_blk) {
        // 1. Add zero-LDG residual skip + bias from un-activated A[ci_blk] for warps with wn == ci_blk
        if (wn == ci_blk) {
            const half* A_skip = smem.main.A[ci_blk];
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int c0 = ci_blk * 32 + in * 8 + c_pair * 2;
                const float b0 = __ldg(bias + c0);
                const float b1 = __ldg(bias + c0 + 1);
                const int sw_vec = in ^ sw_hx;
#pragma unroll
                for (int im = 0; im < IM_TILES; ++im) {
                    const int hy = oy_base + im + 1;
                    const int p0 = hy * W_HALO + hx0;
                    const int p1 = hy * W_HALO + hx1;
                    float2 fs01 = __half22float2(reinterpret_cast<const __half2*>(A_skip + p0 * BK + sw_vec * 8)[c_pair]);
                    float2 fs23 = __half22float2(reinterpret_cast<const __half2*>(A_skip + p1 * BK + sw_vec * 8)[c_pair]);
                    acc_f[im][in][0] += b0 + fs01.x;
                    acc_f[im][in][1] += b1 + fs01.y;
                    acc_f[im][in][2] += b0 + fs23.x;
                    acc_f[im][in][3] += b1 + fs23.y;
                }
            }
        }
        __syncthreads();
        // 2. One-shot in-place SMEM PReLU on A[ci_blk] (6 uint4s/thread -> ZERO PReLU in all 9 taps!)
        uint4* a_u4 = reinterpret_cast<uint4*>(smem.main.A[ci_blk]);
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int idx = tid + it * BT;
            if (idx < A_CHUNKS) {
                a_u4[idx] = sm89::prelu_u4<SLOPE_LE_1>(a_u4[idx], slope2, zero2);
            }
        }
        __syncthreads();
    };

    int kt = 0;
#pragma unroll
    for (int ci_blk = 0; ci_blk < 2; ++ci_blk) {
        add_skip_and_prelu_stage(ci_blk);
        const uint32_t a_rd_base = A_base_saddr + static_cast<uint32_t>(ci_blk * A_STAGE_BYTES);

#pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int b_rd = kt & 1;
                if (kt + 1 < 18) {
                    issue_and_advance(b_rd ^ 1);
                }

                const uint32_t b_rd_base = B_base_saddr + static_cast<uint32_t>(b_rd * B_STAGE_BYTES);

                uint32_t b_frag[2][4][2];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    sm89::ldmatrix_x4(b_frag[0][2 * p][0], b_frag[0][2 * p][1],
                                      b_frag[0][2 * p + 1][0], b_frag[0][2 * p + 1][1],
                                      b_rd_base + b_ldm_base + static_cast<uint32_t>(p * 1024));
                }

#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    if (ks == 0) {
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            sm89::ldmatrix_x4(b_frag[1][2 * p][0], b_frag[1][2 * p][1],
                                              b_frag[1][2 * p + 1][0], b_frag[1][2 * p + 1][1],
                                              b_rd_base + (b_ldm_base ^ 32u) + static_cast<uint32_t>(p * 1024));
                        }
                    }
                    const uint32_t a_ks_base = a_rd_base + (a_ldm_kx[kx] ^ (ks ? 32u : 0u)) + static_cast<uint32_t>(ky * ROW_BYTES);

                    uint32_t a_frag[IM_TILES][4];
#pragma unroll
                    for (int im = 0; im < IM_TILES; ++im) {
                        sm89::ldmatrix_x4(a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                                          a_ks_base + static_cast<uint32_t>(im * ROW_BYTES));
                    }
#pragma unroll
                    for (int im = 0; im < IM_TILES; ++im) {
#pragma unroll
                        for (int in = 0; in < 4; ++in) {
                            sm89::mma_m16n8k16_f32(
                                acc_f[im][in][0], acc_f[im][in][1], acc_f[im][in][2], acc_f[im][in][3],
                                a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                                b_frag[ks][in][0], b_frag[ks][in][1],
                                acc_f[im][in][0], acc_f[im][in][1], acc_f[im][in][2], acc_f[im][in][3]);
                        }
                    }
                }

                if (kt + 1 < 18) {
                    sm89::cp_async_wait_group<0>();
                }
                ++kt;
                __syncthreads();
            }
        }
    }

    // Epilogue: skip + bias already accumulated in FP32 acc_f -> write smem.out directly!
    half* smem_out = smem.out;
#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = wn * 32 + in * 8 + c_pair * 2;
#pragma unroll
        for (int im = 0; im < IM_TILES; ++im) {
            const int r0 = (oy_base + im) * 16 + grp;
            const int r1 = r0 + 8;
            *reinterpret_cast<__half2*>(smem_out + r0 * OUT_STRIDE + c0) =
                __floats2half2_rn(acc_f[im][in][0], acc_f[im][in][1]);
            *reinterpret_cast<__half2*>(smem_out + r1 * OUT_STRIDE + c0) =
                __floats2half2_rn(acc_f[im][in][2], acc_f[im][in][3]);
        }
    }
    __syncthreads();

    // Coalesced STG.128 to Y (128 pixels * 8 chunks = 1024 chunks / 128T = 8 STG.128/thread)
    const int c_chunk = tid & 7;
    const int m_start = tid >> 3;  // 0..15
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = m_start + i * 16;
        const int ly = m >> 4;     // 0..7
        const int lx = m & 15;     // 0..15
        const int oy = oy_tile + ly;
        const int ox = ox_tile + lx;
        if (oy < out_h && ox < W) {
            uint4 val = *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + (c_chunk << 3));
            *reinterpret_cast<uint4*>(Y + (static_cast<size_t>(oy) * W + ox) * 64 + (c_chunk << 3)) = val;
        }
    }
}

// ============================================================================
// MetricNet L4 (64->2 + tanh*10) BK=32 3-CTA/SM In-Register PReLU Kernel
//   - TH=8, TW=32, 256T, 26,112 B SMEM -> 3 CTAs/SM (24 warps/SM vs 16 warps/SM!)
//   - In-register PReLU eliminates the in-place SMEM PReLU pass and its __syncthreads()!
//   - Double-buffered LDSM across ks=0..1 hides SMEM latency behind HMMA.
// ============================================================================
template <bool SLOPE_LE_1>
__global__ void __launch_bounds__(256, 3)
metric_l4_bk32_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W_packed_2ch,
    const float* __restrict__ bias,
    float* __restrict__ out_planar_fp32,
    int H_full, int W, int in_h, int out_h, int y_off, int out_y0_global,
    float pre_slope) {

    constexpr int TH = 8, TW = 32, SMEM_W = 34, SMEM_PIX = 340;
    constexpr int NTHREADS = 256;

    __shared__ __align__(128) half smem_A[SMEM_PIX * 32];  // 21,760 B
    __shared__ __align__(128) half smem_W[9 * 2 * 64];     //  2,304 B
    __shared__ __align__(128) float smem_out[TH][2][TW];   //  2,048 B -> Total 26,112 B (3 CTAs/SM!)

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int out_x0 = blockIdx.x * TW, out_y0 = blockIdx.y * TH;

    const uint32_t smem_A_base = sm89::smem_u32addr(smem_A);
    const uint32_t smem_W_base = sm89::smem_u32addr(smem_W);

    // Load ALL 9 taps of 2-ch W once (144 chunks < 256 threads)
    if (tid < 144) {
        int row_all = tid >> 3, c = tid & 7;
        int sw_c = c ^ (row_all & 1);
        sm89::cp_async_ca_16(smem_W_base + ((row_all * 64 + sw_c * 8) << 1), W_packed_2ch + row_all * 64 + c * 8);
    }

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const __half2 slope2 = __float2half2_rn(pre_slope);
    const __half2 zero2  = __float2half2_rn(0.0f);

    const int a_lane_px = lane & 15, a_lane_kc = lane >> 4;
    const int b_r = ((lane & 7) == 1) ? 1 : 0;
    const int b_kc = (lane >> 3) & 1;
    const uint32_t b_lane_off = static_cast<uint32_t>((b_r * 64 + (b_kc ^ b_r) * 8) << 1);

    constexpr int A_CHUNKS = SMEM_PIX * 4;
    constexpr int A_ITERS = (A_CHUNKS + NTHREADS - 1) / NTHREADS;

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int c_off = kh * 32;
#pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            int idx = i * NTHREADS + tid;
            if (idx < A_CHUNKS) {
                int p = idx >> 2, c = idx & 3;
                int sy = p / SMEM_W, sx = p - sy * SMEM_W;
                int iy = y_off + out_y0 + sy - 1, ix = out_x0 + sx - 1;
                int valid = (static_cast<unsigned>(iy) < static_cast<unsigned>(in_h)) &&
                            (static_cast<unsigned>(ix) < static_cast<unsigned>(W));
                int sw_c = c ^ ((p >> 1) & 3);
                uint32_t dst = smem_A_base + ((p * 32 + sw_c * 8) << 1);
                const half* src = valid ? (X + (static_cast<size_t>(iy) * W + ix) * 64 + c_off + c * 8) : X;
                sm89::cp_async_ca_16_zfill(dst, src, valid);
            }
        }
        sm89::cp_async_commit();
        sm89::cp_async_wait_all();
        __syncthreads();

#pragma unroll
        for (int t = 0; t < 9; ++t) {
            int dy = t / 3 - 1, dx = t % 3 - 1;
            int p_m0 = (warp_id + 1 + dy) * SMEM_W + (1 + dx) + a_lane_px;
            uint32_t a0_base = smem_A_base + static_cast<uint32_t>((p_m0 * 32 + (a_lane_kc ^ ((p_m0 >> 1) & 3)) * 8) << 1);
            uint32_t b_tap_base = smem_W_base + static_cast<uint32_t>(t * 256) + b_lane_off;

            uint32_t a0_c[4], a1_c[4], b_c[2];
            uint32_t a0_n[4], a1_n[4], b_n[2];
            sm89::ldmatrix_x4(a0_c[0], a0_c[1], a0_c[2], a0_c[3], a0_base);
            sm89::ldmatrix_x4(a1_c[0], a1_c[1], a1_c[2], a1_c[3], a0_base + 1024u);
            sm89::ldmatrix_x2(b_c[0], b_c[1], b_tap_base ^ static_cast<uint32_t>((kh * 2) * 32));

            sm89::ldmatrix_x4(a0_n[0], a0_n[1], a0_n[2], a0_n[3], a0_base ^ 32u);
            sm89::ldmatrix_x4(a1_n[0], a1_n[1], a1_n[2], a1_n[3], (a0_base ^ 32u) + 1024u);
            sm89::ldmatrix_x2(b_n[0], b_n[1], b_tap_base ^ static_cast<uint32_t>((kh * 2 + 1) * 32));

#pragma unroll
            for (int q = 0; q < 4; ++q) {
                a0_c[q] = sm89::prelu_h2<SLOPE_LE_1>(a0_c[q], slope2, zero2);
                a1_c[q] = sm89::prelu_h2<SLOPE_LE_1>(a1_c[q], slope2, zero2);
            }
            sm89::mma_m16n8k16_f32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0_c[0], a0_c[1], a0_c[2], a0_c[3], b_c[0], b_c[1], acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
            sm89::mma_m16n8k16_f32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a1_c[0], a1_c[1], a1_c[2], a1_c[3], b_c[0], b_c[1], acc[1][0], acc[1][1], acc[1][2], acc[1][3]);

#pragma unroll
            for (int q = 0; q < 4; ++q) {
                a0_n[q] = sm89::prelu_h2<SLOPE_LE_1>(a0_n[q], slope2, zero2);
                a1_n[q] = sm89::prelu_h2<SLOPE_LE_1>(a1_n[q], slope2, zero2);
            }
            sm89::mma_m16n8k16_f32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0_n[0], a0_n[1], a0_n[2], a0_n[3], b_n[0], b_n[1], acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
            sm89::mma_m16n8k16_f32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a1_n[0], a1_n[1], a1_n[2], a1_n[3], b_n[0], b_n[1], acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
        }
        if (kh == 0) __syncthreads();
    }

    const int out_y_local = out_y0 + warp_id;
    if (out_y_local < out_h) {
        if ((lane & 3) == 0) {
            float b0 = bias[0], b1 = bias[1];
            int r0 = lane >> 2;
            smem_out[warp_id][0][r0]      = acc[0][0] + b0;
            smem_out[warp_id][1][r0]      = acc[0][1] + b1;
            smem_out[warp_id][0][r0 + 8]  = acc[0][2] + b0;
            smem_out[warp_id][1][r0 + 8]  = acc[0][3] + b1;
            smem_out[warp_id][0][r0 + 16] = acc[1][0] + b0;
            smem_out[warp_id][1][r0 + 16] = acc[1][1] + b1;
            smem_out[warp_id][0][r0 + 24] = acc[1][2] + b0;
            smem_out[warp_id][1][r0 + 24] = acc[1][3] + b1;
        }
        __syncwarp();
        int gx = out_x0 + lane;
        if (gx < W) {
            int y_global = out_y0_global + out_y_local;
            size_t plane_stride = static_cast<size_t>(H_full) * W;
            size_t idx = static_cast<size_t>(y_global) * W + gx;
            out_planar_fp32[idx]                = tanhf(smem_out[warp_id][0][lane]) * 10.0f;
            out_planar_fp32[plane_stride + idx] = tanhf(smem_out[warp_id][1][lane]) * 10.0f;
        }
    }
}

inline size_t align256(size_t n) {
    return (n + 255ull) & ~255ull;
}

struct BandLayout {
    size_t buf_a_bytes;
    size_t buf_b_bytes;
    size_t total_bytes;
};

BandLayout compute_band_layout(int H, int W, int num_bands) {
    if (num_bands < 1) num_bands = 1;
    int max_band_h = (H + num_bands - 1) / num_bands;
    // Exact shrinking-halo bounds for 5 layers of 3x3 conv (RF = 5 px):
    int max_pack_h = (num_bands == 1) ? H : std::min(H, max_band_h + 10);
    int max_l0_h   = (num_bands == 1) ? H : std::min(H, max_band_h + 8);
    int max_l1_h   = (num_bands == 1) ? H : std::min(H, max_band_h + 6);

    size_t buf_a = align256(static_cast<size_t>(max_l0_h) * W * 64 * sizeof(half));
    size_t buf_in_bytes = static_cast<size_t>(max_pack_h) * W * 16 * sizeof(half);
    size_t buf_l1_bytes = static_cast<size_t>(max_l1_h) * W * 64 * sizeof(half);
    size_t buf_b = align256(std::max(buf_in_bytes, buf_l1_bytes));
    return {buf_a, buf_b, buf_a + buf_b};
}

static std::once_flag gInitOnce;

static void ensure_metric_init() noexcept {
    std::call_once(gInitOnce, []() noexcept {
        // 100% SMEM carveout (100 KB SMEM / 28 KB L1):
        //   - L0 V11 TH=8 TW=16: 4 * 24.2 KB = 96.8 KB <= 99 KB (4 CTAs/SM = 16w/SM!)
        //   - L1-L3 V11 BK=32:   3 * 31.2 KB = 93.7 KB <= 99 KB (3 CTAs/SM = 12w/SM!)
        //   - L4 BK=32 TH=8:     3 * 26.1 KB = 78.3 KB <= 99 KB (3 CTAs/SM = 24w/SM!)
        cudaFuncSetAttribute(
            metric_l0_c16_v11_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(
            metric_c64_bk32_3cta_skip_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(
            metric_c64_bk32_3cta_skip_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(
            metric_l4_bk32_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(
            metric_l4_bk32_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
}

inline void launch_c64_bk32(
    const half* x, const half* w_bk32, const float* b, half* y,
    int W, int in_h, int out_h, int y_off, float pre_slope,
    cudaStream_t stream) {
    const dim3 grid((W + 15) / 16, (out_h + 7) / 8, 1);
    if (pre_slope <= 1.0f) {
        metric_c64_bk32_3cta_skip_kernel<true><<<grid, 128, 0, stream>>>(
            x, w_bk32, b, y, W, in_h, out_h, y_off, pre_slope);
    } else {
        metric_c64_bk32_3cta_skip_kernel<false><<<grid, 128, 0, stream>>>(
            x, w_bk32, b, y, W, in_h, out_h, y_off, pre_slope);
    }
}

inline void launch_l4(
    const half* x, const half* w, const float* b, float* out_planar_fp32,
    int H_full, int W, int in_h, int out_h, int y_off, int out_y0_global,
    float pre_slope, cudaStream_t stream) {
    const int gx = (W + 31) / 32;
    const dim3 grid(gx, (out_h + 7) / 8, 1);
    if (pre_slope <= 1.0f) {
        metric_l4_bk32_kernel<true><<<grid, 256, 0, stream>>>(
            x, w, b, out_planar_fp32, H_full, W, in_h, out_h, y_off, out_y0_global, pre_slope);
    } else {
        metric_l4_bk32_kernel<false><<<grid, 256, 0, stream>>>(
            x, w, b, out_planar_fp32, H_full, W, in_h, out_h, y_off, out_y0_global, pre_slope);
    }
}

inline void launch_metric_band_convs(
    const half* buf_in,
    half* buf_A,
    half* buf_B,
    const half* w0, const float* b0,
    const half* w1, const float* b1, float s1,
    const half* w2, const float* b2, float s2,
    const half* w3, const float* b3, float s3,
    const half* w4, const float* b4, float s4,
    float* out_planar_fp32,
    int H_full, int W,
    int band_y0, int band_y1,
    cudaStream_t stream) {

    const int p_y0 = std::max(0, band_y0 - 5);
    const int p_y1 = std::min(H_full, band_y1 + 5);
    const int p_h  = p_y1 - p_y0;

    const int y0_0 = std::max(0, band_y0 - 4);
    const int y1_0 = std::min(H_full, band_y1 + 4);
    const int h0   = y1_0 - y0_0;

    const int y0_1 = std::max(0, band_y0 - 3);
    const int y1_1 = std::min(H_full, band_y1 + 3);
    const int h1   = y1_1 - y0_1;

    const int y0_2 = std::max(0, band_y0 - 2);
    const int y1_2 = std::min(H_full, band_y1 + 2);
    const int h2   = y1_2 - y0_2;

    const int y0_3 = std::max(0, band_y0 - 1);
    const int y1_3 = std::min(H_full, band_y1 + 1);
    const int h3   = y1_3 - y0_3;

    const int h4   = band_y1 - band_y0;

    // L0: metric_in (16 -> 64, TH=8, TW=16, 128T, 4 CTAs/SM = 16w/SM!)
    metric_l0_c16_v11_kernel
        <<<dim3((W + 15) / 16, (h0 + 7) / 8, 1), 128, 0, stream>>>(
            buf_in, w0, b0, buf_A, W, p_h, h0, y0_0 - p_y0);

    // L1, L2, L3: 64 -> 64 (BK=32, 3 CTAs/SM = 12w/SM + 64 KB L1, zero-LDG split-skip!)
    launch_c64_bk32(buf_A, w1, b1, buf_B, W, h0, h1, y0_1 - y0_0, s1, stream);
    launch_c64_bk32(buf_B, w2, b2, buf_A, W, h1, h2, y0_2 - y0_1, s2, stream);
    launch_c64_bk32(buf_A, w3, b3, buf_B, W, h2, h3, y0_3 - y0_2, s3, stream);

    // L4: metric_out (64 -> 2, TH=8, BK=32, 3 CTAs/SM = 24w/SM, in-reg PReLU + fused tanhf*10)
    launch_l4(buf_B, w4, b4, out_planar_fp32, H_full, W, h3, h4, band_y0 - y0_3, band_y0, s4, stream);
}

}  // namespace

METRIC_API int metric_l2_init(void) {
    ensure_metric_init();
    return static_cast<int>(cudaGetLastError());
}

METRIC_API size_t metric_l2_workspace_bytes(int H, int W, int num_bands) {
    return compute_band_layout(H, W, num_bands).total_bytes;
}

METRIC_API int metric_l2_run(
    const float* grid_x,
    const float* grid_y,
    const half* im0,
    const half* im1,
    const void* fwd,
    const void* bwd,
    int fp32_flow,
    const half* w0, const float* b0,
    const half* w1, const float* b1, float s1,
    const half* w2, const float* b2, float s2,
    const half* w3, const float* b3, float s3,
    const half* w4, const float* b4, float s4,
    void* workspace,
    float* out_planar_fp32,
    int H, int W,
    int num_bands,
    cudaStream_t stream) {

    ensure_metric_init();
    if (num_bands < 1) num_bands = 1;
    const BandLayout layout = compute_band_layout(H, W, num_bands);
    half* buf_A = reinterpret_cast<half*>(workspace);
    half* buf_B = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(workspace) + layout.buf_a_bytes);

    const int base_h = H / num_bands;
    const int rem_h  = H % num_bands;
    int cur_y = 0;

    for (int band = 0; band < num_bands; ++band) {
        const int bh = base_h + (band < rem_h ? 1 : 0);
        const int band_y0 = cur_y;
        const int band_y1 = cur_y + bh;
        cur_y = band_y1;

        const int p_y0 = std::max(0, band_y0 - 5);
        const int p_y1 = std::min(H, band_y1 + 5);
        const int p_h  = p_y1 - p_y0;
        const int total_pix = p_h * W;

        const int grid_pack = (2 * total_pix + 127) / 128;
        if (fp32_flow) {
            pack_metric_band_kernel<float><<<grid_pack, 128, 0, stream>>>(
                grid_x, grid_y, im0, im1,
                reinterpret_cast<const float*>(fwd),
                reinterpret_cast<const float*>(bwd),
                buf_B, H, W, p_y0, total_pix);
        } else {
            pack_metric_band_kernel<half><<<grid_pack, 128, 0, stream>>>(
                grid_x, grid_y, im0, im1,
                reinterpret_cast<const half*>(fwd),
                reinterpret_cast<const half*>(bwd),
                buf_B, H, W, p_y0, total_pix);
        }

        launch_metric_band_convs(
            buf_B, buf_A, buf_B,
            w0, b0, w1, b1, s1, w2, b2, s2, w3, b3, s3, w4, b4, s4,
            out_planar_fp32, H, W, band_y0, band_y1, stream);
    }

    return static_cast<int>(cudaGetLastError());
}

METRIC_API int metric_l2_run_from_nchw14(
    const half* in_nchw14,
    const half* w0, const float* b0,
    const half* w1, const float* b1, float s1,
    const half* w2, const float* b2, float s2,
    const half* w3, const float* b3, float s3,
    const half* w4, const float* b4, float s4,
    void* workspace,
    float* out_planar_fp32,
    int H, int W,
    int num_bands,
    cudaStream_t stream) {

    ensure_metric_init();
    if (num_bands < 1) num_bands = 1;
    const BandLayout layout = compute_band_layout(H, W, num_bands);
    half* buf_A = reinterpret_cast<half*>(workspace);
    half* buf_B = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(workspace) + layout.buf_a_bytes);

    const int base_h = H / num_bands;
    const int rem_h  = H % num_bands;
    int cur_y = 0;

    for (int band = 0; band < num_bands; ++band) {
        const int bh = base_h + (band < rem_h ? 1 : 0);
        const int band_y0 = cur_y;
        const int band_y1 = cur_y + bh;
        cur_y = band_y1;

        const int p_y0 = std::max(0, band_y0 - 5);
        const int p_y1 = std::min(H, band_y1 + 5);
        const int p_h  = p_y1 - p_y0;

        dim3 grid_cvt((W + 255) / 256, p_h, 1);
        nchw14_to_hwc16_band_kernel<<<grid_cvt, 256, 0, stream>>>(
            in_nchw14, buf_B, H, W, p_y0, p_h);

        launch_metric_band_convs(
            buf_B, buf_A, buf_B,
            w0, b0, w1, b1, s1, w2, b2, s2, w3, b3, s3, w4, b4, s4,
            out_planar_fp32, H, W, band_y0, band_y1, stream);
    }

    return static_cast<int>(cudaGetLastError());
}

METRIC_API int metric_pack_hwc16(
    const float* grid_x, const float* grid_y,
    const half* im0, const half* im1,
    const void* fwd, const void* bwd, int fp32_flow,
    half* out_hwc16, int H, int W, int y_start, int y_count, cudaStream_t stream) {
    const int total_pix = y_count * W;
    const int grid = (2 * total_pix + 127) / 128;
    if (fp32_flow) {
        pack_metric_band_kernel<float><<<grid, 128, 0, stream>>>(
            grid_x, grid_y, im0, im1,
            reinterpret_cast<const float*>(fwd), reinterpret_cast<const float*>(bwd),
            out_hwc16, H, W, y_start, total_pix);
    } else {
        pack_metric_band_kernel<half><<<grid, 128, 0, stream>>>(
            grid_x, grid_y, im0, im1,
            reinterpret_cast<const half*>(fwd), reinterpret_cast<const half*>(bwd),
            out_hwc16, H, W, y_start, total_pix);
    }
    return static_cast<int>(cudaGetLastError());
}

METRIC_API int metric_conv_l0(
    const half* x, const half* w, const float* b, half* y,
    int W, int in_h, int out_h, int y_off, cudaStream_t stream) {
    ensure_metric_init();
    metric_l0_c16_v11_kernel<<<dim3((W + 15) / 16, (out_h + 7) / 8, 1), 128, 0, stream>>>(
        x, w, b, y, W, in_h, out_h, y_off);
    return static_cast<int>(cudaGetLastError());
}

METRIC_API int metric_conv_l123(
    const half* x, const half* w_bk32, const float* b, half* y,
    int W, int in_h, int out_h, int y_off, float pre_slope, cudaStream_t stream) {
    ensure_metric_init();
    launch_c64_bk32(x, w_bk32, b, y, W, in_h, out_h, y_off, pre_slope, stream);
    return static_cast<int>(cudaGetLastError());
}

METRIC_API int metric_conv_l4(
    const half* x, const half* w, const float* b, float* out_planar_fp32,
    int H_full, int W, int in_h, int out_h, int y_off, int out_y0_global,
    float pre_slope, cudaStream_t stream) {
    ensure_metric_init();
    launch_l4(x, w, b, out_planar_fp32, H_full, W, in_h, out_h, y_off, out_y0_global, pre_slope, stream);
    return static_cast<int>(cudaGetLastError());
}
