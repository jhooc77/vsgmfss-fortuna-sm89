#pragma once
// ============================================================================
// SM89 (Ada Lovelace) Fused In-SMEM Winograd F(2x2, 3x3) FP16->FP32 Header
// ============================================================================
// Guarantees:
//   - Strict FP16->FP32 Tensor Core accumulation (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32)
//   - 0 HMMA16, 0 QMMA, 0B register spill, 0 LDL/STL, 0 CALL
//   - Two zero-spill variants:
//       1) wino_f2x2_bn64_kernel (256T, 1 CTA/SM, M=48 [8x24], BN=64, 73,856 B dyn SMEM)
//          -> Fastest on CI=2*CO joined layers (128->64, 256->128; beats Direct bk64!)
//       2) wino_f2x2_bn32_kernel (128T, 2 CTAs/SM, M=48 [8x24], BN=32, 49,408 B dyn SMEM)
//          -> Supports arbitrary CO % 32 == 0 (32, 64, 96, 128, 192, 256)
//   - Full L2-banded coordinates [y_out_lo, y_out_hi), y_out_base, y_in_base, [y_in_valid_lo, y_in_valid_hi)
//   - Zero-Concat 2-pointer joined input (X0[CI0] + X1[CI1]) with independent pre-PReLU slopes & band bases
//   - Fused epilogue: 1-pass FP32 A^T along u -> FP16 Z -> FP32 A along v + Bias + 1-way/2-way Skip Add
//     + optional Post-PReLU(slope <= 1.0) or ReLU -> coalesced 128-bit uint4 global stores
//   - Weight layout U_packed (precomputed on GPU in FP64 -> FP16 with post-cast finiteness check):
//       BN=64: [CO/64, CI/16, 16(u*4+v), 64(n), 16(k)] FP16
//       BN=32: [CO/32, CI/16, 16(u*4+v), 32(n), 16(k)] FP16
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sm89_wino {

enum PreActMode : int {
    PRE_NONE      = 0,
    PRE_PRELU_LE1 = 1,  // exact for all 43 GMFSS GridNet slopes in [-0.00605, 0.35915] <= 1.0
    PRE_RELU      = 2,
};

enum PostActMode : int {
    POST_NONE      = 0,
    POST_PRELU_LE1 = 1,
    POST_RELU      = 2,
};

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr, int valid) {
    int src_size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_full(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_ca_16_full(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t h2_to_u32(__half2 v) {
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <int PRE_MODE>
__device__ __forceinline__ __half2 apply_pre_h2(uint32_t packed, __half2 slope2) {
    __half2 x = *reinterpret_cast<const __half2*>(&packed);
    if constexpr (PRE_MODE == PRE_NONE) {
        return x;
    } else if constexpr (PRE_MODE == PRE_PRELU_LE1) {
        return __hmax2(x, __hmul2(x, slope2));
    } else {
        const __half2 z = __float2half2_rn(0.0f);
        return __hmax2(x, z);
    }
}

template <int POST_MODE>
__device__ __forceinline__ float2 apply_post_f2(float2 v, float slope) {
    if constexpr (POST_MODE == POST_NONE) {
        return v;
    } else if constexpr (POST_MODE == POST_PRELU_LE1) {
        v.x = fmaxf(v.x, v.x * slope);
        v.y = fmaxf(v.y, v.y * slope);
        return v;
    } else {
        v.x = fmaxf(v.x, 0.0f);
        v.y = fmaxf(v.y, 0.0f);
        return v;
    }
}

__device__ __forceinline__ float2 load_skip_f2(const __half* ptr, size_t off) {
    uint32_t raw = *reinterpret_cast<const uint32_t*>(ptr + off);
    return __half22float2(*reinterpret_cast<const __half2*>(&raw));
}

// ============================================================================
// Kernel 1: V4-BN64 (256T, 1 CTA/SM, M=48 [8x24], BN=64, 73,856 B dyn SMEM)
//   - Optimal for CO % 64 == 0 & joined CI = 2*CO (128->64, 256->128)
//   - Supports 1-ptr or 2-ptr zero-Concat (X0[CI0] + X1[CI1]), banded Y coords,
//     optional Bias, 1-way/2-way Skip Add, and Post-PReLU/ReLU.
// ============================================================================
template <
    int PRE_MODE0,
    int PRE_MODE1,
    bool IS_JOINED,
    bool HAS_BIAS,
    bool ADD_SKIP1,
    bool ADD_SKIP2,
    int POST_MODE,
    bool F32_BT = false,
    bool DUAL_OUT = false
>
__global__ void __launch_bounds__(256, 1)
wino_f2x2_bn64_kernel(
    const __half* __restrict__ X0,
    const __half* __restrict__ X1,
    const __half* __restrict__ U_packed64,
    const float* __restrict__ bias,
    const __half* __restrict__ skip1,
    const __half* __restrict__ skip2,
    __half* __restrict__ Y,
    int CI0,
    int CI1,
    int CO,
    int W,
    int y_out_lo,
    int y_out_hi,
    int y_out_base,
    int y_in_base0,
    int y_in_base1,
    int y_in_valid_lo,
    int y_in_valid_hi,
    int y_skip1_base,
    int y_skip2_base,
    float pre_slope0,
    float pre_slope1,
    float post_slope,
    __half* __restrict__ Y_full = nullptr,
    int y_core_lo = 0,
    int y_core_hi = 0
) {
    constexpr int TH = 8, TW = 24, MT_X = 12, M = 48, M_TILES = 3;
    constexpr int HALO_W = 26, HALO_PX = 260, HALO_STRIDE = 261;
    constexpr int V_BYTES = 24576;
    constexpr int U_HALF_BYTES = 16384;
    constexpr int NTHREADS = 256;

    extern __shared__ __align__(128) char smem_raw[];
    __half* smem_V = reinterpret_cast<__half*>(smem_raw);
    __half* smem_U0 = reinterpret_cast<__half*>(smem_raw + V_BYTES);
    __half* smem_U1 = reinterpret_cast<__half*>(smem_raw + V_BYTES + U_HALF_BYTES);
    char* smem_X0_ptr = smem_raw + V_BYTES + 2 * U_HALF_BYTES;

    const uint32_t smem_V_addr = smem_u32(smem_V);
    const uint32_t smem_U0_addr = smem_u32(smem_U0);
    const uint32_t smem_U1_addr = smem_u32(smem_U1);
    const uint32_t smem_X0_addr = smem_u32(smem_X0_ptr);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int v_id = warp_id >> 1;  // 0..3
    const int nh = warp_id & 1;     // 0..1
    const int lane = tid & 31;

    const int out_x0 = blockIdx.x * TW;
    const int out_y0 = y_out_lo + blockIdx.y * TH;
    if (out_y0 >= y_out_hi) return;
    const int bn = blockIdx.z;
    const int co_base = bn * 64;

    const int K0 = CI0 >> 4;
    const int K_TOTAL = (CI0 + (IS_JOINED ? CI1 : 0)) >> 4;

    // Precompute valid mask & pixel index relative to y_in_base0 (only 3 ints -> 0B spill!)
    int x_valid_mask = 0;
    int32_t x_pix0[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int idx = i * NTHREADS + tid;
        if (idx < HALO_PX * 2) {
            int p = idx >> 1;
            int sy = p / HALO_W, sx = p - sy * HALO_W;
            int in_y = out_y0 + sy - 1;
            int in_x = out_x0 + sx - 1;
            if (in_y >= y_in_valid_lo && in_y < y_in_valid_hi &&
                static_cast<unsigned>(in_x) < static_cast<unsigned>(W)) {
                x_valid_mask |= (1 << i);
                x_pix0[i] = (in_y - y_in_base0) * W + in_x;
            } else {
                x_pix0[i] = 0;
            }
        } else {
            x_pix0[i] = 0;
        }
    }
    const int32_t pix_delta_1 = (y_in_base0 - y_in_base1) * W;

    const __half* U_bn = U_packed64 + static_cast<size_t>(bn) * K_TOTAL * (16 * 64 * 16);

    auto load_X = [&](int ks) {
        const bool use_x1 = IS_JOINED && (ks >= K0);
        const __half* X_src = use_x1 ? X1 : X0;
        const int stride_c = use_x1 ? CI1 : CI0;
        const int c_off = (use_x1 ? (ks - K0) : ks) << 4;
        const int32_t p_delta = use_x1 ? pix_delta_1 : 0;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int idx = i * NTHREADS + tid;
            if (idx < HALO_PX * 2) {
                int p = idx >> 1, ck = idx & 1;
                uint32_t s_off = static_cast<uint32_t>((ck * HALO_STRIDE + p) << 4);
                int v = (x_valid_mask >> i) & 1;
                const __half* gptr = v
                    ? (X_src + static_cast<size_t>(x_pix0[i] + p_delta) * stride_c + c_off + (ck << 3))
                    : X_src;
                cp_async_cg_16(smem_X0_addr + s_off, gptr, v);
            }
        }
    };

    auto load_U_half = [&](int half_idx, int ks) {
        uint32_t ubase = half_idx ? smem_U1_addr : smem_U0_addr;
        const __half* src_h = U_bn + static_cast<size_t>(ks) * (16 * 64 * 16) + half_idx * (8 * 64 * 16);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = i * NTHREADS + tid;
            int row_all = idx >> 1, ck = idx & 1;
            uint32_t s_off = static_cast<uint32_t>((row_all * 2 + (ck ^ ((row_all >> 2) & 1))) << 4);
            cp_async_cg_16_full(ubase + s_off, src_h + (idx << 3));
        }
    };

    const int a_lane_row = lane & 15, a_lane_ck = lane >> 4;
    const uint32_t a_v_base = smem_V_addr + static_cast<uint32_t>(
        ((v_id * M + a_lane_row) * 2 + (a_lane_ck ^ ((a_lane_row >> 2) & 1))) << 4);
    const int b_lane_r = ((lane >> 4) << 3) | (lane & 7), b_lane_ck = (lane >> 3) & 1;
    const uint32_t b_slot_off = static_cast<uint32_t>(
        (((v_id * 64 + nh * 32 + b_lane_r) * 2) + (b_lane_ck ^ ((b_lane_r >> 2) & 1))) << 4);

    float acc[4][M_TILES][4][4];
    #pragma unroll
    for (int u = 0; u < 4; ++u)
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                acc[u][mi][ni][0] = acc[u][mi][ni][1] = acc[u][mi][ni][2] = acc[u][mi][ni][3] = 0.0f;

    const __half2 slope0_h2 = __float2half2_rn(pre_slope0);
    const __half2 slope1_h2 = __float2half2_rn(pre_slope1);

    load_X(0);
    load_U_half(0, 0);
    cp_async_commit();
    load_U_half(1, 0);
    cp_async_commit();

    #pragma unroll 1
    for (int ks = 0; ks < K_TOTAL; ++ks) {
        cp_async_wait<1>();
        __syncthreads();

        const bool use_s1 = IS_JOINED && (ks >= K0);
        const __half2 cur_slope2 = use_s1 ? slope1_h2 : slope0_h2;

        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            int pair = rep * NTHREADS + tid;
            if (pair < M * 8) {
                int m = pair >> 3, h2_idx = pair & 7;
                int ty = m / MT_X, tx = m - ty * MT_X;
                int ck = h2_idx >> 2, sub_h2 = h2_idx & 3;
                int phys_ck = ck ^ ((m >> 2) & 1);
                const uint32_t* x_ck = reinterpret_cast<const uint32_t*>(smem_X0_ptr) + ck * (HALO_STRIDE * 4) + sub_h2;
                int p0 = (2 * ty) * HALO_W + 2 * tx;
                uint32_t* v_dst = reinterpret_cast<uint32_t*>(smem_V) + (m * 2 + phys_ck) * 4 + sub_h2;
                constexpr int V_SLOT_U32 = M * 8;

                auto rd_x = [&](int p_off) -> __half2 {
                    uint32_t raw = x_ck[p_off * 4];
                    if constexpr (IS_JOINED && (PRE_MODE0 != PRE_MODE1)) {
                        return use_s1 ? apply_pre_h2<PRE_MODE1>(raw, cur_slope2)
                                      : apply_pre_h2<PRE_MODE0>(raw, cur_slope2);
                    } else {
                        return apply_pre_h2<PRE_MODE0>(raw, cur_slope2);
                    }
                };

                if constexpr (F32_BT) {
                    float2 t[4][4];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float2 d0 = __half22float2(rd_x(p0 + 0 * HALO_W + c));
                        float2 d1 = __half22float2(rd_x(p0 + 1 * HALO_W + c));
                        float2 d2 = __half22float2(rd_x(p0 + 2 * HALO_W + c));
                        float2 d3 = __half22float2(rd_x(p0 + 3 * HALO_W + c));
                        t[0][c].x = d0.x - d2.x; t[0][c].y = d0.y - d2.y;
                        t[1][c].x = d1.x + d2.x; t[1][c].y = d1.y + d2.y;
                        t[2][c].x = d2.x - d1.x; t[2][c].y = d2.y - d1.y;
                        t[3][c].x = d3.x - d1.x; t[3][c].y = d3.y - d1.y;
                    }
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        v_dst[(u * 4 + 0) * V_SLOT_U32] = h2_to_u32(__floats2half2_rn(t[u][0].x - t[u][2].x, t[u][0].y - t[u][2].y));
                        v_dst[(u * 4 + 1) * V_SLOT_U32] = h2_to_u32(__floats2half2_rn(t[u][1].x + t[u][2].x, t[u][1].y + t[u][2].y));
                        v_dst[(u * 4 + 2) * V_SLOT_U32] = h2_to_u32(__floats2half2_rn(t[u][2].x - t[u][1].x, t[u][2].y - t[u][1].y));
                        v_dst[(u * 4 + 3) * V_SLOT_U32] = h2_to_u32(__floats2half2_rn(t[u][3].x - t[u][1].x, t[u][3].y - t[u][1].y));
                    }
                } else {
                    __half2 t[4][4];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        __half2 d0 = rd_x(p0 + 0 * HALO_W + c);
                        __half2 d1 = rd_x(p0 + 1 * HALO_W + c);
                        __half2 d2 = rd_x(p0 + 2 * HALO_W + c);
                        __half2 d3 = rd_x(p0 + 3 * HALO_W + c);
                        t[0][c] = __hsub2(d0, d2);
                        t[1][c] = __hadd2(d1, d2);
                        t[2][c] = __hsub2(d2, d1);
                        t[3][c] = __hsub2(d3, d1);
                    }
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        v_dst[(u * 4 + 0) * V_SLOT_U32] = h2_to_u32(__hsub2(t[u][0], t[u][2]));
                        v_dst[(u * 4 + 1) * V_SLOT_U32] = h2_to_u32(__hadd2(t[u][1], t[u][2]));
                        v_dst[(u * 4 + 2) * V_SLOT_U32] = h2_to_u32(__hsub2(t[u][2], t[u][1]));
                        v_dst[(u * 4 + 3) * V_SLOT_U32] = h2_to_u32(__hsub2(t[u][3], t[u][1]));
                    }
                }
            }
        }
        __syncthreads();

        if (ks + 1 < K_TOTAL) {
            load_X(ks + 1);
            cp_async_commit();
        }

        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t b_base = smem_U0_addr + static_cast<uint32_t>(u * 8192) + b_slot_off;
            const uint32_t a_base = a_v_base + static_cast<uint32_t>(u * 4 * M * 32);
            uint32_t b0[4], b1[4];
            ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], b_base);
            ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], b_base + 512u);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                uint32_t a[4];
                ldmatrix_x4(a[0], a[1], a[2], a[3], a_base + static_cast<uint32_t>(mi * 512));
                mma_m16n8k16_f32(acc[u][mi][0][0], acc[u][mi][0][1], acc[u][mi][0][2], acc[u][mi][0][3], a[0], a[1], a[2], a[3], b0[0], b0[1]);
                mma_m16n8k16_f32(acc[u][mi][1][0], acc[u][mi][1][1], acc[u][mi][1][2], acc[u][mi][1][3], a[0], a[1], a[2], a[3], b0[2], b0[3]);
                mma_m16n8k16_f32(acc[u][mi][2][0], acc[u][mi][2][1], acc[u][mi][2][2], acc[u][mi][2][3], a[0], a[1], a[2], a[3], b1[0], b1[1]);
                mma_m16n8k16_f32(acc[u][mi][3][0], acc[u][mi][3][1], acc[u][mi][3][2], acc[u][mi][3][3], a[0], a[1], a[2], a[3], b1[2], b1[3]);
            }
        }

        if (ks + 1 < K_TOTAL) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (ks + 1 < K_TOTAL) {
            load_U_half(0, ks + 1);
            cp_async_commit();
        }

        #pragma unroll
        for (int u = 2; u < 4; ++u) {
            const uint32_t b_base = smem_U1_addr + static_cast<uint32_t>((u - 2) * 8192) + b_slot_off;
            const uint32_t a_base = a_v_base + static_cast<uint32_t>(u * 4 * M * 32);
            uint32_t b0[4], b1[4];
            ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], b_base);
            ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], b_base + 512u);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                uint32_t a[4];
                ldmatrix_x4(a[0], a[1], a[2], a[3], a_base + static_cast<uint32_t>(mi * 512));
                mma_m16n8k16_f32(acc[u][mi][0][0], acc[u][mi][0][1], acc[u][mi][0][2], acc[u][mi][0][3], a[0], a[1], a[2], a[3], b0[0], b0[1]);
                mma_m16n8k16_f32(acc[u][mi][1][0], acc[u][mi][1][1], acc[u][mi][1][2], acc[u][mi][1][3], a[0], a[1], a[2], a[3], b0[2], b0[3]);
                mma_m16n8k16_f32(acc[u][mi][2][0], acc[u][mi][2][1], acc[u][mi][2][2], acc[u][mi][2][3], a[0], a[1], a[2], a[3], b1[0], b1[1]);
                mma_m16n8k16_f32(acc[u][mi][3][0], acc[u][mi][3][1], acc[u][mi][3][2], acc[u][mi][3][3], a[0], a[1], a[2], a[3], b1[2], b1[3]);
            }
        }

        if (ks + 1 < K_TOTAL) {
            __syncthreads();
            load_U_half(1, ks + 1);
            cp_async_commit();
        }
    }

    // 1-pass FP32 A^T along u -> FP16 Z (49,152 B) -> FP32 A along v + Bias + Skip + PostAct -> smem_out (24,576 B)
    __syncthreads();
    uint32_t* smem_Z_h2 = reinterpret_cast<uint32_t*>(smem_raw);
    uint32_t* smem_out_h2 = reinterpret_cast<uint32_t*>(smem_raw + 49152);
    const int g = lane >> 2, t = lane & 3;
    const int swz_g = ((g >> 1) & 3) << 2;
    constexpr int Z_RY_H2 = M * 16, Z_V_H2 = 2 * Z_RY_H2, Z_NH_H2 = 4 * Z_V_H2;

    uint32_t* z0_v = smem_Z_h2 + nh * Z_NH_H2 + v_id * Z_V_H2;
    uint32_t* z1_v = z0_v + Z_RY_H2;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int m0 = mi * 16 + g, m1 = m0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int q = (ni * 4 + t) ^ swz_g;
            z0_v[m0 * 16 + q] = h2_to_u32(__floats2half2_rn((acc[0][mi][ni][0] + acc[1][mi][ni][0]) + acc[2][mi][ni][0], (acc[0][mi][ni][1] + acc[1][mi][ni][1]) + acc[2][mi][ni][1]));
            z0_v[m1 * 16 + q] = h2_to_u32(__floats2half2_rn((acc[0][mi][ni][2] + acc[1][mi][ni][2]) + acc[2][mi][ni][2], (acc[0][mi][ni][3] + acc[1][mi][ni][3]) + acc[2][mi][ni][3]));
            z1_v[m0 * 16 + q] = h2_to_u32(__floats2half2_rn((acc[1][mi][ni][0] - acc[2][mi][ni][0]) + acc[3][mi][ni][0], (acc[1][mi][ni][1] - acc[2][mi][ni][1]) + acc[3][mi][ni][1]));
            z1_v[m1 * 16 + q] = h2_to_u32(__floats2half2_rn((acc[1][mi][ni][2] - acc[2][mi][ni][2]) + acc[3][mi][ni][2], (acc[1][mi][ni][3] - acc[2][mi][ni][3]) + acc[3][mi][ni][3]));
        }
    }
    __syncthreads();

    #pragma unroll
    for (int rep = 0; rep < 6; ++rep) {
        int idx = rep * NTHREADS + tid;
        int m = idx >> 5, q32 = idx & 31;
        int nh_e = q32 >> 4, q = q32 & 15;
        int ty = m / MT_X, tx = m - ty * MT_X;
        int phys_q = q ^ (((m >> 1) & 3) << 2);
        int base_h2 = nh_e * Z_NH_H2 + m * 16 + phys_q;
        float2 bv = HAS_BIAS ? (*reinterpret_cast<const float2*>(bias + co_base + q32 * 2)) : make_float2(0.0f, 0.0f);

        auto ld_f2 = [&](int off) -> float2 {
            uint32_t raw = smem_Z_h2[off];
            return __half22float2(*reinterpret_cast<const __half2*>(&raw));
        };
        float2 z00 = ld_f2(base_h2 + 0 * Z_V_H2), z01 = ld_f2(base_h2 + 1 * Z_V_H2);
        float2 z02 = ld_f2(base_h2 + 2 * Z_V_H2), z03 = ld_f2(base_h2 + 3 * Z_V_H2);
        float2 z10 = ld_f2(base_h2 + 0 * Z_V_H2 + Z_RY_H2), z11 = ld_f2(base_h2 + 1 * Z_V_H2 + Z_RY_H2);
        float2 z12 = ld_f2(base_h2 + 2 * Z_V_H2 + Z_RY_H2), z13 = ld_f2(base_h2 + 3 * Z_V_H2 + Z_RY_H2);

        int ry0 = 2 * ty, rx0 = 2 * tx;
        auto finish = [&](int ry, int rx, float2 v) -> uint32_t {
            if constexpr (ADD_SKIP1 || ADD_SKIP2) {
                int oy = out_y0 + ry, ox = out_x0 + rx;
                if (oy < y_out_hi && ox < W) {
                    if constexpr (ADD_SKIP1) {
                        size_t off1 = (static_cast<size_t>(oy - y_skip1_base) * W + ox) * CO + co_base + q32 * 2;
                        float2 s1 = load_skip_f2(skip1, off1);
                        v.x += s1.x; v.y += s1.y;
                    }
                    if constexpr (ADD_SKIP2) {
                        size_t off2 = (static_cast<size_t>(oy - y_skip2_base) * W + ox) * CO + co_base + q32 * 2;
                        float2 s2 = load_skip_f2(skip2, off2);
                        v.x += s2.x; v.y += s2.y;
                    }
                }
            }
            v = apply_post_f2<POST_MODE>(v, post_slope);
            return h2_to_u32(__floats2half2_rn(v.x, v.y));
        };

        smem_out_h2[((ry0    ) * TW + rx0    ) * 32 + q32] = finish(ry0,     rx0,     make_float2((z00.x + z01.x) + z02.x + bv.x, (z00.y + z01.y) + z02.y + bv.y));
        smem_out_h2[((ry0    ) * TW + rx0 + 1) * 32 + q32] = finish(ry0,     rx0 + 1, make_float2((z01.x - z02.x) + z03.x + bv.x, (z01.y - z02.y) + z03.y + bv.y));
        smem_out_h2[((ry0 + 1) * TW + rx0    ) * 32 + q32] = finish(ry0 + 1, rx0,     make_float2((z10.x + z11.x) + z12.x + bv.x, (z10.y + z11.y) + z12.y + bv.y));
        smem_out_h2[((ry0 + 1) * TW + rx0 + 1) * 32 + q32] = finish(ry0 + 1, rx0 + 1, make_float2((z11.x - z12.x) + z13.x + bv.x, (z11.y - z12.y) + z13.y + bv.y));
    }
    __syncthreads();

    #pragma unroll
    for (int rep = 0; rep < 6; ++rep) {
        int u = rep * NTHREADS + tid;
        int pix = u >> 3, ck = u & 7;
        int ry = pix / TW, rx = pix - ry * TW;
        int oy = out_y0 + ry, ox = out_x0 + rx;
        if (oy < y_out_hi && ox < W) {
            uint4 val = reinterpret_cast<const uint4*>(smem_out_h2)[u];
            *reinterpret_cast<uint4*>(Y + (static_cast<size_t>(oy - y_out_base) * W + ox) * CO + co_base + (ck << 3)) = val;
            if constexpr (DUAL_OUT) {
                if (oy >= y_core_lo && oy < y_core_hi) {
                    *reinterpret_cast<uint4*>(Y_full + (static_cast<size_t>(oy) * W + ox) * CO + co_base + (ck << 3)) = val;
                }
            }
        }
    }
}

// ============================================================================
// Kernel 2: V3C-BN32 (128T, 2 CTAs/SM, M=48 [8x24], BN=32, 49,408 B dyn SMEM)
//   - Supports arbitrary CO % 32 == 0 (32, 64, 96, 128, 192, 256)
// ============================================================================
template <
    int PRE_MODE0,
    bool HAS_BIAS,
    bool ADD_SKIP1,
    int POST_MODE,
    bool F32_BT = false
>
__global__ void __launch_bounds__(128, 2)
wino_f2x2_bn32_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ U_packed32,
    const float* __restrict__ bias,
    const __half* __restrict__ skip1,
    __half* __restrict__ Y,
    int CI,
    int CO,
    int W,
    int y_out_lo,
    int y_out_hi,
    int y_out_base,
    int y_in_base,
    int y_in_valid_lo,
    int y_in_valid_hi,
    int y_skip1_base,
    float pre_slope,
    float post_slope
) {
    constexpr int TH = 8, TW = 24, MT_X = 12, M = 48, M_TILES = 3;
    constexpr int HALO_W = 26, HALO_PX = 260, HALO_STRIDE = 261;
    constexpr int V_BYTES = 24576, U_HALF_BYTES = 8192, NTHREADS = 128;

    extern __shared__ __align__(128) char smem_raw[];
    __half* smem_V = reinterpret_cast<__half*>(smem_raw);
    __half* smem_U0 = reinterpret_cast<__half*>(smem_raw + V_BYTES);
    __half* smem_U1 = reinterpret_cast<__half*>(smem_raw + V_BYTES + U_HALF_BYTES);
    char* smem_X0_ptr = smem_raw + V_BYTES + 2 * U_HALF_BYTES;

    const uint32_t smem_V_addr = smem_u32(smem_V);
    const uint32_t smem_U0_addr = smem_u32(smem_U0);
    const uint32_t smem_U1_addr = smem_u32(smem_U1);
    const uint32_t smem_X0_addr = smem_u32(smem_X0_ptr);

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int out_x0 = blockIdx.x * TW;
    const int out_y0 = y_out_lo + blockIdx.y * TH;
    if (out_y0 >= y_out_hi) return;
    const int bn = blockIdx.z;
    const int co_base = bn * 32;
    const int K_STEPS = CI >> 4;

    int x_valid_mask = 0;
    int32_t x_g_off[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int idx = i * NTHREADS + tid;
        if (idx < HALO_PX * 2) {
            int p = idx >> 1, ck = idx & 1;
            int sy = p / HALO_W, sx = p - sy * HALO_W;
            int in_y = out_y0 + sy - 1, in_x = out_x0 + sx - 1;
            if (in_y >= y_in_valid_lo && in_y < y_in_valid_hi &&
                static_cast<unsigned>(in_x) < static_cast<unsigned>(W)) {
                x_valid_mask |= (1 << i);
                x_g_off[i] = ((in_y - y_in_base) * W + in_x) * CI + (ck << 3);
            } else x_g_off[i] = 0;
        } else x_g_off[i] = 0;
    }

    const __half* U_bn = U_packed32 + static_cast<size_t>(bn) * K_STEPS * (16 * 32 * 16);

    auto load_X = [&](int ks) {
        int c_off = ks << 4;
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            int idx = i * NTHREADS + tid;
            if (idx < HALO_PX * 2) {
                int p = idx >> 1, ck = idx & 1;
                uint32_t s_off = static_cast<uint32_t>((ck * HALO_STRIDE + p) << 4);
                int v = (x_valid_mask >> i) & 1;
                cp_async_cg_16(smem_X0_addr + s_off, v ? (X + x_g_off[i] + c_off) : X, v);
            }
        }
    };
    auto load_U_half = [&](int half_idx, int ks) {
        uint32_t ubase = half_idx ? smem_U1_addr : smem_U0_addr;
        const __half* src_h = U_bn + static_cast<size_t>(ks) * (16 * 32 * 16) + half_idx * (8 * 32 * 16);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = i * NTHREADS + tid;
            int row_all = idx >> 1, ck = idx & 1;
            uint32_t s_off = static_cast<uint32_t>((row_all * 2 + (ck ^ ((row_all >> 2) & 1))) << 4);
            cp_async_cg_16_full(ubase + s_off, src_h + (idx << 3));
        }
    };

    const int a_lane_row = lane & 15, a_lane_ck = lane >> 4;
    const uint32_t a_v_base = smem_V_addr + static_cast<uint32_t>(((warp_id * M + a_lane_row) * 2 + (a_lane_ck ^ ((a_lane_row >> 2) & 1))) << 4);
    const int b_lane_r = ((lane >> 4) << 3) | (lane & 7), b_lane_ck = (lane >> 3) & 1;
    const uint32_t b_slot_off = static_cast<uint32_t>(((warp_id * 32 + b_lane_r) * 2 + (b_lane_ck ^ ((b_lane_r >> 2) & 1))) << 4);

    float acc[4][M_TILES][4][4];
    #pragma unroll
    for (int u = 0; u < 4; ++u)
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                acc[u][mi][ni][0] = acc[u][mi][ni][1] = acc[u][mi][ni][2] = acc[u][mi][ni][3] = 0.0f;

    const __half2 pre_slope2 = __float2half2_rn(pre_slope);

    load_X(0);
    load_U_half(0, 0);
    cp_async_commit();
    load_U_half(1, 0);
    cp_async_commit();

    #pragma unroll 1
    for (int ks = 0; ks < K_STEPS; ++ks) {
        cp_async_wait<1>();
        __syncthreads();

        #pragma unroll
        for (int rep = 0; rep < 3; ++rep) {
            int pair = rep * NTHREADS + tid;
            int m = pair >> 3, h2_idx = pair & 7;
            int ty = m / MT_X, tx = m - ty * MT_X;
            int ck = h2_idx >> 2, sub_h2 = h2_idx & 3;
            int phys_ck = ck ^ ((m >> 2) & 1);
            const uint32_t* x_ck = reinterpret_cast<const uint32_t*>(smem_X0_ptr) + ck * (HALO_STRIDE * 4) + sub_h2;
            int p0 = (2 * ty) * HALO_W + 2 * tx;
            uint32_t* v_dst = reinterpret_cast<uint32_t*>(smem_V) + (m * 2 + phys_ck) * 4 + sub_h2;
            constexpr int V_SLOT_U32 = M * 8;

            if constexpr (F32_BT) {
                float2 t[4][4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float2 d0 = __half22float2(apply_pre_h2<PRE_MODE0>(x_ck[(p0 + 0 * HALO_W + c) * 4], pre_slope2));
                    float2 d1 = __half22float2(apply_pre_h2<PRE_MODE0>(x_ck[(p0 + 1 * HALO_W + c) * 4], pre_slope2));
                    float2 d2 = __half22float2(apply_pre_h2<PRE_MODE0>(x_ck[(p0 + 2 * HALO_W + c) * 4], pre_slope2));
                    float2 d3 = __half22float2(apply_pre_h2<PRE_MODE0>(x_ck[(p0 + 3 * HALO_W + c) * 4], pre_slope2));
                    t[0][c].x = d0.x - d2.x; t[0][c].y = d0.y - d2.y;
                    t[1][c].x = d1.x + d2.x; t[1][c].y = d1.y + d2.y;
                    t[2][c].x = d2.x - d1.x; t[2][c].y = d2.y - d1.y;
                    t[3][c].x = d3.x - d1.x; t[3][c].y = d3.y - d1.y;
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    v_dst[(u * 4 + 0) * V_SLOT_U32] = h2_to_u32(__floats2half2_rn(t[u][0].x - t[u][2].x, t[u][0].y - t[u][2].y));
                    v_dst[(u * 4 + 1) * V_SLOT_U32] = h2_to_u32(__floats2half2_rn(t[u][1].x + t[u][2].x, t[u][1].y + t[u][2].y));
                    v_dst[(u * 4 + 2) * V_SLOT_U32] = h2_to_u32(__floats2half2_rn(t[u][2].x - t[u][1].x, t[u][2].y - t[u][1].y));
                    v_dst[(u * 4 + 3) * V_SLOT_U32] = h2_to_u32(__floats2half2_rn(t[u][3].x - t[u][1].x, t[u][3].y - t[u][1].y));
                }
            } else {
                __half2 t[4][4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    __half2 d0 = apply_pre_h2<PRE_MODE0>(x_ck[(p0 + 0 * HALO_W + c) * 4], pre_slope2);
                    __half2 d1 = apply_pre_h2<PRE_MODE0>(x_ck[(p0 + 1 * HALO_W + c) * 4], pre_slope2);
                    __half2 d2 = apply_pre_h2<PRE_MODE0>(x_ck[(p0 + 2 * HALO_W + c) * 4], pre_slope2);
                    __half2 d3 = apply_pre_h2<PRE_MODE0>(x_ck[(p0 + 3 * HALO_W + c) * 4], pre_slope2);
                    t[0][c] = __hsub2(d0, d2);
                    t[1][c] = __hadd2(d1, d2);
                    t[2][c] = __hsub2(d2, d1);
                    t[3][c] = __hsub2(d3, d1);
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    v_dst[(u * 4 + 0) * V_SLOT_U32] = h2_to_u32(__hsub2(t[u][0], t[u][2]));
                    v_dst[(u * 4 + 1) * V_SLOT_U32] = h2_to_u32(__hadd2(t[u][1], t[u][2]));
                    v_dst[(u * 4 + 2) * V_SLOT_U32] = h2_to_u32(__hsub2(t[u][2], t[u][1]));
                    v_dst[(u * 4 + 3) * V_SLOT_U32] = h2_to_u32(__hsub2(t[u][3], t[u][1]));
                }
            }
        }
        __syncthreads();

        if (ks + 1 < K_STEPS) {
            load_X(ks + 1);
            cp_async_commit();
        }

        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t b_base = smem_U0_addr + static_cast<uint32_t>(u * 4096) + b_slot_off;
            const uint32_t a_base = a_v_base + static_cast<uint32_t>(u * 4 * M * 32);
            uint32_t b0[4], b1[4];
            ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], b_base);
            ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], b_base + 512u);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                uint32_t a[4];
                ldmatrix_x4(a[0], a[1], a[2], a[3], a_base + static_cast<uint32_t>(mi * 512));
                mma_m16n8k16_f32(acc[u][mi][0][0], acc[u][mi][0][1], acc[u][mi][0][2], acc[u][mi][0][3], a[0], a[1], a[2], a[3], b0[0], b0[1]);
                mma_m16n8k16_f32(acc[u][mi][1][0], acc[u][mi][1][1], acc[u][mi][1][2], acc[u][mi][1][3], a[0], a[1], a[2], a[3], b0[2], b0[3]);
                mma_m16n8k16_f32(acc[u][mi][2][0], acc[u][mi][2][1], acc[u][mi][2][2], acc[u][mi][2][3], a[0], a[1], a[2], a[3], b1[0], b1[1]);
                mma_m16n8k16_f32(acc[u][mi][3][0], acc[u][mi][3][1], acc[u][mi][3][2], acc[u][mi][3][3], a[0], a[1], a[2], a[3], b1[2], b1[3]);
            }
        }

        if (ks + 1 < K_STEPS) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (ks + 1 < K_STEPS) {
            load_U_half(0, ks + 1);
            cp_async_commit();
        }

        #pragma unroll
        for (int u = 2; u < 4; ++u) {
            const uint32_t b_base = smem_U1_addr + static_cast<uint32_t>((u - 2) * 4096) + b_slot_off;
            const uint32_t a_base = a_v_base + static_cast<uint32_t>(u * 4 * M * 32);
            uint32_t b0[4], b1[4];
            ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], b_base);
            ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], b_base + 512u);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                uint32_t a[4];
                ldmatrix_x4(a[0], a[1], a[2], a[3], a_base + static_cast<uint32_t>(mi * 512));
                mma_m16n8k16_f32(acc[u][mi][0][0], acc[u][mi][0][1], acc[u][mi][0][2], acc[u][mi][0][3], a[0], a[1], a[2], a[3], b0[0], b0[1]);
                mma_m16n8k16_f32(acc[u][mi][1][0], acc[u][mi][1][1], acc[u][mi][1][2], acc[u][mi][1][3], a[0], a[1], a[2], a[3], b0[2], b0[3]);
                mma_m16n8k16_f32(acc[u][mi][2][0], acc[u][mi][2][1], acc[u][mi][2][2], acc[u][mi][2][3], a[0], a[1], a[2], a[3], b1[0], b1[1]);
                mma_m16n8k16_f32(acc[u][mi][3][0], acc[u][mi][3][1], acc[u][mi][3][2], acc[u][mi][3][3], a[0], a[1], a[2], a[3], b1[2], b1[3]);
            }
        }

        if (ks + 1 < K_STEPS) {
            __syncthreads();
            load_U_half(1, ks + 1);
            cp_async_commit();
        }
    }

    __syncthreads();
    uint32_t* smem_Z_h2 = reinterpret_cast<uint32_t*>(smem_raw);
    uint32_t* smem_out_h2 = reinterpret_cast<uint32_t*>(smem_raw + 24576);
    const int g = lane >> 2, t = lane & 3;
    const int swz_g = ((g >> 1) & 3) << 2;
    constexpr int Z_RY_H2 = M * 16, Z_V_H2 = 2 * Z_RY_H2;

    uint32_t* z0_v = smem_Z_h2 + warp_id * Z_V_H2;
    uint32_t* z1_v = z0_v + Z_RY_H2;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int m0 = mi * 16 + g, m1 = m0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int q = (ni * 4 + t) ^ swz_g;
            z0_v[m0 * 16 + q] = h2_to_u32(__floats2half2_rn((acc[0][mi][ni][0] + acc[1][mi][ni][0]) + acc[2][mi][ni][0], (acc[0][mi][ni][1] + acc[1][mi][ni][1]) + acc[2][mi][ni][1]));
            z0_v[m1 * 16 + q] = h2_to_u32(__floats2half2_rn((acc[0][mi][ni][2] + acc[1][mi][ni][2]) + acc[2][mi][ni][2], (acc[0][mi][ni][3] + acc[1][mi][ni][3]) + acc[2][mi][ni][3]));
            z1_v[m0 * 16 + q] = h2_to_u32(__floats2half2_rn((acc[1][mi][ni][0] - acc[2][mi][ni][0]) + acc[3][mi][ni][0], (acc[1][mi][ni][1] - acc[2][mi][ni][1]) + acc[3][mi][ni][1]));
            z1_v[m1 * 16 + q] = h2_to_u32(__floats2half2_rn((acc[1][mi][ni][2] - acc[2][mi][ni][2]) + acc[3][mi][ni][2], (acc[1][mi][ni][3] - acc[2][mi][ni][3]) + acc[3][mi][ni][3]));
        }
    }
    __syncthreads();

    #pragma unroll
    for (int rep = 0; rep < 6; ++rep) {
        int idx = rep * NTHREADS + tid;
        int m = idx >> 4, q = idx & 15;
        int ty = m / MT_X, tx = m - ty * MT_X;
        int phys_q = q ^ (((m >> 1) & 3) << 2);
        int base_h2 = m * 16 + phys_q;
        float2 bv = HAS_BIAS ? (*reinterpret_cast<const float2*>(bias + co_base + q * 2)) : make_float2(0.0f, 0.0f);
        auto ld_f2 = [&](int off) -> float2 {
            uint32_t raw = smem_Z_h2[off];
            return __half22float2(*reinterpret_cast<const __half2*>(&raw));
        };
        float2 z00 = ld_f2(0 * Z_V_H2 + base_h2), z01 = ld_f2(1 * Z_V_H2 + base_h2);
        float2 z02 = ld_f2(2 * Z_V_H2 + base_h2), z03 = ld_f2(3 * Z_V_H2 + base_h2);
        float2 z10 = ld_f2(0 * Z_V_H2 + Z_RY_H2 + base_h2), z11 = ld_f2(1 * Z_V_H2 + Z_RY_H2 + base_h2);
        float2 z12 = ld_f2(2 * Z_V_H2 + Z_RY_H2 + base_h2), z13 = ld_f2(3 * Z_V_H2 + Z_RY_H2 + base_h2);
        int ry0 = 2 * ty, rx0 = 2 * tx;
        auto finish = [&](int ry, int rx, float2 v) -> uint32_t {
            if constexpr (ADD_SKIP1) {
                int oy = out_y0 + ry, ox = out_x0 + rx;
                if (oy < y_out_hi && ox < W) {
                    size_t off1 = (static_cast<size_t>(oy - y_skip1_base) * W + ox) * CO + co_base + q * 2;
                    float2 s1 = load_skip_f2(skip1, off1);
                    v.x += s1.x; v.y += s1.y;
                }
            }
            v = apply_post_f2<POST_MODE>(v, post_slope);
            return h2_to_u32(__floats2half2_rn(v.x, v.y));
        };
        smem_out_h2[((ry0    ) * TW + rx0    ) * 16 + q] = finish(ry0,     rx0,     make_float2((z00.x + z01.x) + z02.x + bv.x, (z00.y + z01.y) + z02.y + bv.y));
        smem_out_h2[((ry0    ) * TW + rx0 + 1) * 16 + q] = finish(ry0,     rx0 + 1, make_float2((z01.x - z02.x) + z03.x + bv.x, (z01.y - z02.y) + z03.y + bv.y));
        smem_out_h2[((ry0 + 1) * TW + rx0    ) * 16 + q] = finish(ry0 + 1, rx0,     make_float2((z10.x + z11.x) + z12.x + bv.x, (z10.y + z11.y) + z12.y + bv.y));
        smem_out_h2[((ry0 + 1) * TW + rx0 + 1) * 16 + q] = finish(ry0 + 1, rx0 + 1, make_float2((z11.x - z12.x) + z13.x + bv.x, (z11.y - z12.y) + z13.y + bv.y));
    }
    __syncthreads();

    #pragma unroll
    for (int rep = 0; rep < 6; ++rep) {
        int u = rep * NTHREADS + tid;
        int pix = u >> 2, ck = u & 3;
        int ry = pix / TW, rx = pix - ry * TW;
        int oy = out_y0 + ry, ox = out_x0 + rx;
        if (oy < y_out_hi && ox < W) {
            *reinterpret_cast<uint4*>(Y + (static_cast<size_t>(oy - y_out_base) * W + ox) * CO + co_base + (ck << 3)) =
                reinterpret_cast<const uint4*>(smem_out_h2)[u];
        }
    }
}

static constexpr int WINO_BN64_SMEM_BYTES = 73856;
static constexpr int WINO_BN32_SMEM_BYTES = 49408;

template <typename KernelT>
inline cudaError_t configure_wino_smem(KernelT fn, int smem_bytes) {
    cudaError_t e = cudaFuncSetAttribute((const void*)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    if (e != cudaSuccess) return e;
    return cudaFuncSetAttribute((const void*)fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
}

}  // namespace sm89_wino
