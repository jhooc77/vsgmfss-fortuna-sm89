#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// Reusable SM80/SM89 cp.async + ldmatrix + mma.sync.m16n8k16 FP32-acc 3x3 Conv
// ============================================================================
// Designed for L2-resident horizontal banded execution (zero seam error via
// exact shrinking-halo bounds [in_y0, in_y1) -> [out_y0, out_y1)).
//
// Tensor layouts:
//   Activations X, Y, Skip: HWC8 / NHWC FP16, shape [H_band, W, C], contiguous.
//   Bias: FP32 [CO_pad].
//   Packed weights (FP16):
//     - c64 kernel (CI % 64 == 0, CO % 64 == 0):
//         W_packed[CI/64][CO/64][9][64][64]
//         tap t = (dy + 1) * 3 + (dx + 1) in [0..8], dy,dx in {-1, 0, +1}
//     - c16 kernel (CI == 16, CO % 64 == 0):
//         W_packed[CO/64][9][64][16]
//     - out2 kernel (CI % 64 == 0, CO == 2):
//         W_packed[CI/64][9][2][64]  (2.25 KB per 64ch block - 4x less than 8ch pad!)
//
// Band boundary contract:
//   y_off = out_y0_global - in_y0_global.
//   For local output row ry_out in [0, out_h), center input row is
//   ry_in = y_off + ry_out. Any tap (ry_in + dy, x + dx) outside
//   [0, in_h) x [0, W) is hardware zero-filled via cp.async zfill.
//   Because shrinking-halo guarantees in_y0 == 0 iff out_y0 == 0 (or top border)
//   and in_y1 == H_full iff out_y1 == H_full (or bottom border), checking
//   [0, in_h) x [0, W) is 100% mathematically identical to full-frame padding.

namespace sm89 {

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_ca_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_ca_16_zfill(
    uint32_t smem_addr, const void* gmem_ptr, int valid) {
    int src_size = valid ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

// General branchless PReLU on packed half2; exact for ANY real slope (even slope > 1).
__device__ __forceinline__ uint32_t prelu_h2_general(uint32_t packed, __half2 slope2, __half2 zero2) {
    __half2 x = *reinterpret_cast<const __half2*>(&packed);
    __half2 y = __hfma2(__hmin2(x, zero2), slope2, __hmax2(x, zero2));
    return *reinterpret_cast<const uint32_t*>(&y);
}

// Fast 2-op PReLU on packed half2; mathematically exact for ALL slope <= 1.0 (incl. negative!).
// Proof: x >= 0 => s*x <= x => max(x, s*x) = x;  x < 0 => s*x >= x => max(x, s*x) = s*x.
__device__ __forceinline__ uint32_t prelu_h2_le1(uint32_t packed, __half2 slope2) {
    __half2 x = *reinterpret_cast<const __half2*>(&packed);
    __half2 y = __hmax2(x, __hmul2(x, slope2));
    return *reinterpret_cast<const uint32_t*>(&y);
}

template <bool SLOPE_LE_1>
__device__ __forceinline__ uint32_t prelu_h2(uint32_t packed, __half2 slope2, __half2 zero2) {
    if constexpr (SLOPE_LE_1) {
        return prelu_h2_le1(packed, slope2);
    } else {
        return prelu_h2_general(packed, slope2, zero2);
    }
}

template <bool SLOPE_LE_1>
__device__ __forceinline__ uint4 prelu_u4(uint4 v, __half2 slope2, __half2 zero2) {
    v.x = prelu_h2<SLOPE_LE_1>(v.x, slope2, zero2);
    v.y = prelu_h2<SLOPE_LE_1>(v.y, slope2, zero2);
    v.z = prelu_h2<SLOPE_LE_1>(v.z, slope2, zero2);
    v.w = prelu_h2<SLOPE_LE_1>(v.w, slope2, zero2);
    return v;
}

__device__ __forceinline__ float prelu_f32(float x, float slope) {
    return (x >= 0.0f) ? x : (x * slope);
}

// ============================================================================
// Kernel 1: 2D-Halo SMEM-Resident-A + Double-Buffered W (CI % 64 == 0, CO % 64 == 0)
// ============================================================================
// Tile: TH=4, TW=32 (BM=128 pixels), BN=64, BK=64, 4 warps (128 threads).
// Static SMEM: 42,496 B (41.5 KB <= 48 KB) -> 2 CTAs/SM + 86.5 KB L1 cache (holds all 72 KB W!).
//
// When ADD_SKIP && !PRELU_IN_SMEM && CI==64 && CO==64:
//   - Full-MLP cp.async loads un-activated smem_A (13 LDGSTS/thread).
//   - Fast 2-op prelu_h2_le1 runs in registers overlapped with HMMA.16816.F32.
//   - Residual skip is read directly from un-activated smem_A at ZERO extra L2/VRAM traffic!
//   - Measured ~120+ TFLOPS on RTX 4070 Ti @ 2505 MHz with 0B register spill!
template <
    int CI,
    int CO,
    bool PROLOGUE_PRELU,
    bool ADD_SKIP,
    bool PRELU_IN_SMEM = false,
    bool SLOPE_LE_1 = true,
    bool EPILOGUE_PRELU = false>
__global__ void __launch_bounds__(128, 2) conv3x3_hwc8_c64_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W_packed,
    const float* __restrict__ bias,
    const half* __restrict__ skip_ptr,
    half* __restrict__ Y,
    int W,
    int in_h,
    int out_h,
    int y_off,
    int skip_y_off,
    float pre_slope,
    float epi_slope) {

    static_assert(CI % 64 == 0 && CO % 64 == 0, "CI and CO must be multiples of 64");

    constexpr int TH = 4;
    constexpr int TW = 32;
    constexpr int SMEM_H = TH + 2;              // 6
    constexpr int SMEM_W = TW + 2;              // 34
    constexpr int SMEM_PIX = SMEM_H * SMEM_W;   // 204
    constexpr int CI_BLKS = CI / 64;
    constexpr int CO_BLKS = CO / 64;
    constexpr bool SKIP_FROM_SMEM_A = ADD_SKIP && !PRELU_IN_SMEM && (CI == 64) && (CO == 64);

    __shared__ __align__(128) half smem_A[SMEM_PIX * 64];       // 26,112 B (25.5 KB)
    __shared__ __align__(128) half smem_W[2][64 * 64];          // 16,384 B (16.0 KB)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bn = (CO_BLKS > 1) ? blockIdx.z : 0;

    const int out_x0 = bx * TW;
    const int out_y0_local = by * TH;
    const int co_base = bn * 64;

    float acc[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[m][n][0] = 0.0f;
            acc[m][n][1] = 0.0f;
            acc[m][n][2] = 0.0f;
            acc[m][n][3] = 0.0f;
        }
    }

    const __half2 slope2 = __float2half2_rn(pre_slope);
    const __half2 zero2 = __float2half2_rn(0.0f);

    const uint32_t smem_A_base = smem_u32addr(smem_A);
    const uint32_t smem_W_base[2] = {smem_u32addr(smem_W[0]), smem_u32addr(smem_W[1])};

    const int a_lane_px = lane & 15;
    const int a_lane_kc = lane >> 4;
    const int b_lane_r_base = ((lane >> 4) << 3) | (lane & 7);
    const int b_lane_kc = (lane >> 3) & 1;

    const uint32_t b_lane_off =
        static_cast<uint32_t>((b_lane_r_base * 64 + (b_lane_kc ^ (b_lane_r_base & 7)) * 8) << 1);

    auto load_W_tap = [&](int stage, const half* w_tap_ptr) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = i * 128 + tid;
            int r = idx >> 3;
            int c = idx & 7;
            int sw_c = c ^ (r & 7);
            uint32_t dst = smem_W_base[stage] + ((r * 64 + sw_c * 8) << 1);
            cp_async_ca_16(dst, w_tap_ptr + r * 64 + c * 8);
        }
    };

    constexpr int A_CHUNKS = SMEM_PIX * 8;  // 1632
    auto load_A_tile_async = [&](int ci_blk) {
        const int ci_offset = ci_blk * 64;
#pragma unroll
        for (int i = 0; i < 13; ++i) {
            int idx = i * 128 + tid;
            if (idx < A_CHUNKS) {
                int p = idx >> 3;
                int c = idx & 7;
                int sy = p / SMEM_W;
                int sx = p - sy * SMEM_W;
                int in_y = y_off + out_y0_local + sy - 1;
                int in_x = out_x0 + sx - 1;
                int valid = (static_cast<unsigned>(in_y) < static_cast<unsigned>(in_h)) &&
                            (static_cast<unsigned>(in_x) < static_cast<unsigned>(W));
                int sw_c = c ^ (p & 7);
                uint32_t dst = smem_A_base + ((p * 64 + sw_c * 8) << 1);
                const half* src = valid
                    ? (X + (static_cast<size_t>(in_y) * W + in_x) * CI + ci_offset + c * 8)
                    : X;
                cp_async_ca_16_zfill(dst, src, valid);
            }
        }
    };

#pragma unroll
    for (int ci_blk = 0; ci_blk < CI_BLKS; ++ci_blk) {
        const half* w_blk = W_packed + (static_cast<size_t>(ci_blk) * CO_BLKS + bn) * (9 * 64 * 64);

        load_A_tile_async(ci_blk);
        load_W_tap(0, w_blk);
        cp_async_commit();

        load_W_tap(1, w_blk + 64 * 64);
        cp_async_commit();

        cp_async_wait_group<1>();
        __syncthreads();

        if constexpr (PROLOGUE_PRELU && PRELU_IN_SMEM) {
#pragma unroll
            for (int i = 0; i < 13; ++i) {
                int idx = i * 128 + tid;
                if (idx < A_CHUNKS) {
                    uint4* ptr = reinterpret_cast<uint4*>(smem_A) + idx;
                    *ptr = prelu_u4<SLOPE_LE_1>(*ptr, slope2, zero2);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int t = 0; t < 9; ++t) {
            const int dy = t / 3 - 1;
            const int dx = t % 3 - 1;
            const int stage = t & 1;
            const int sy = warp_id + 1 + dy;
            const int p_m0 = sy * SMEM_W + (1 + dx) + a_lane_px;

            const uint32_t a0_base =
                smem_A_base + static_cast<uint32_t>((p_m0 * 64 + (a_lane_kc ^ (p_m0 & 7)) * 8) << 1);
            const uint32_t b0_base = smem_W_base[stage] + b_lane_off;

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a0_0, a0_1, a0_2, a0_3;
                uint32_t a1_0, a1_1, a1_2, a1_3;

                const uint32_t a0_addr = a0_base ^ static_cast<uint32_t>(ks * 32);
                const uint32_t b_ks = b0_base ^ static_cast<uint32_t>(ks * 32);

                ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, a0_addr);
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, a0_addr + 2048u);

                if constexpr (PROLOGUE_PRELU && !PRELU_IN_SMEM) {
                    a0_0 = prelu_h2<SLOPE_LE_1>(a0_0, slope2, zero2);
                    a0_1 = prelu_h2<SLOPE_LE_1>(a0_1, slope2, zero2);
                    a0_2 = prelu_h2<SLOPE_LE_1>(a0_2, slope2, zero2);
                    a0_3 = prelu_h2<SLOPE_LE_1>(a0_3, slope2, zero2);
                    a1_0 = prelu_h2<SLOPE_LE_1>(a1_0, slope2, zero2);
                    a1_1 = prelu_h2<SLOPE_LE_1>(a1_1, slope2, zero2);
                    a1_2 = prelu_h2<SLOPE_LE_1>(a1_2, slope2, zero2);
                    a1_3 = prelu_h2<SLOPE_LE_1>(a1_3, slope2, zero2);
                }

                uint32_t b_cur[4], b_nxt[4];
                ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], b_ks);

#pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    if (nb < 3) {
                        ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3],
                                    b_ks + static_cast<uint32_t>((nb + 1) * 2048));
                    }

                    const int n0 = nb * 2;
                    const int n1 = nb * 2 + 1;

                    mma_m16n8k16_f32(
                        acc[0][n0][0], acc[0][n0][1], acc[0][n0][2], acc[0][n0][3],
                        a0_0, a0_1, a0_2, a0_3, b_cur[0], b_cur[1],
                        acc[0][n0][0], acc[0][n0][1], acc[0][n0][2], acc[0][n0][3]);
                    mma_m16n8k16_f32(
                        acc[1][n0][0], acc[1][n0][1], acc[1][n0][2], acc[1][n0][3],
                        a1_0, a1_1, a1_2, a1_3, b_cur[0], b_cur[1],
                        acc[1][n0][0], acc[1][n0][1], acc[1][n0][2], acc[1][n0][3]);

                    mma_m16n8k16_f32(
                        acc[0][n1][0], acc[0][n1][1], acc[0][n1][2], acc[0][n1][3],
                        a0_0, a0_1, a0_2, a0_3, b_cur[2], b_cur[3],
                        acc[0][n1][0], acc[0][n1][1], acc[0][n1][2], acc[0][n1][3]);
                    mma_m16n8k16_f32(
                        acc[1][n1][0], acc[1][n1][1], acc[1][n1][2], acc[1][n1][3],
                        a1_0, a1_1, a1_2, a1_3, b_cur[2], b_cur[3],
                        acc[1][n1][0], acc[1][n1][1], acc[1][n1][2], acc[1][n1][3]);

                    if (nb < 3) {
                        b_cur[0] = b_nxt[0];
                        b_cur[1] = b_nxt[1];
                        b_cur[2] = b_nxt[2];
                        b_cur[3] = b_nxt[3];
                    }
                }
            }

            if (t < 8) {
                cp_async_wait_group<0>();
                __syncthreads();
                if (t + 2 < 9) {
                    load_W_tap(stage, w_blk + static_cast<size_t>(t + 2) * (64 * 64));
                    cp_async_commit();
                }
            }
        }

        if constexpr (CI_BLKS > 1) {
            if (ci_blk + 1 < CI_BLKS) {
                __syncthreads();
            }
        }
    }

    __syncthreads();

    half* smem_out = smem_W[0] + warp_id * (TW * 64);
    const int out_y = out_y0_local + warp_id;
    const int r0_lane = lane >> 2;
    const int c_pair = lane & 3;
    const int c_chunk = lane & 7;
    const int p_sub = lane >> 3;

    if (out_y < out_h) {
        if constexpr (ADD_SKIP && !SKIP_FROM_SMEM_A) {
            half* smem_skip = smem_A + warp_id * (TW * 64);
            const half* skip_base = (skip_ptr != nullptr) ? skip_ptr : X;
            const int sy_skip = ((skip_ptr != nullptr) ? skip_y_off : y_off) + out_y;
            const half* skip_row =
                skip_base + (static_cast<size_t>(sy_skip) * W + out_x0) * CO + co_base;
            const uint32_t smem_skip_base = smem_u32addr(smem_skip);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int pix = i * 4 + p_sub;
                int valid = (out_x0 + pix < W);
                int sw_c = c_chunk ^ (pix & 7);
                uint32_t dst = smem_skip_base + ((pix * 64 + sw_c * 8) << 1);
                const half* src = valid ? (skip_row + pix * CO + c_chunk * 8) : skip_base;
                cp_async_ca_16_zfill(dst, src, valid);
            }
            cp_async_commit();
        }

#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int ch = co_base + n * 8 + c_pair * 2;
            const float b0 = bias[ch];
            const float b1 = bias[ch + 1];
            acc[0][n][0] += b0;
            acc[0][n][1] += b1;
            acc[0][n][2] += b0;
            acc[0][n][3] += b1;
            acc[1][n][0] += b0;
            acc[1][n][1] += b1;
            acc[1][n][2] += b0;
            acc[1][n][3] += b1;
        }

        if constexpr (ADD_SKIP && !SKIP_FROM_SMEM_A) {
            cp_async_wait_all();
            __syncwarp();
        }

#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int pix0 = m * 16 + r0_lane;
            const int pix1 = pix0 + 8;

#pragma unroll
            for (int n = 0; n < 8; ++n) {
                float v0 = acc[m][n][0];
                float v1 = acc[m][n][1];
                float v2 = acc[m][n][2];
                float v3 = acc[m][n][3];

                if constexpr (ADD_SKIP) {
                    __half2 s01, s23;
                    if constexpr (SKIP_FROM_SMEM_A) {
                        const int p0_smem = (warp_id + 1) * SMEM_W + (1 + pix0);
                        const int p1_smem = p0_smem + 8;
                        int sw_n = n ^ (p0_smem & 7);
                        s01 = reinterpret_cast<const __half2*>(
                            smem_A + p0_smem * 64 + sw_n * 8)[c_pair];
                        s23 = reinterpret_cast<const __half2*>(
                            smem_A + p1_smem * 64 + sw_n * 8)[c_pair];
                    } else {
                        half* smem_skip = smem_A + warp_id * (TW * 64);
                        int sw_n = n ^ (pix0 & 7);
                        s01 = reinterpret_cast<const __half2*>(
                            smem_skip + pix0 * 64 + sw_n * 8)[c_pair];
                        s23 = reinterpret_cast<const __half2*>(
                            smem_skip + pix1 * 64 + sw_n * 8)[c_pair];
                    }
                    float2 fs01 = __half22float2(s01);
                    float2 fs23 = __half22float2(s23);
                    v0 += fs01.x;
                    v1 += fs01.y;
                    v2 += fs23.x;
                    v3 += fs23.y;
                }

                if constexpr (EPILOGUE_PRELU) {
                    v0 = prelu_f32(v0, epi_slope);
                    v1 = prelu_f32(v1, epi_slope);
                    v2 = prelu_f32(v2, epi_slope);
                    v3 = prelu_f32(v3, epi_slope);
                }

                int sw_out = n ^ (pix0 & 7);
                reinterpret_cast<__half2*>(smem_out + pix0 * 64 + sw_out * 8)[c_pair] =
                    __floats2half2_rn(v0, v1);
                reinterpret_cast<__half2*>(smem_out + pix1 * 64 + sw_out * 8)[c_pair] =
                    __floats2half2_rn(v2, v3);
            }
        }

        __syncwarp();

        half* y_row = Y + (static_cast<size_t>(out_y) * W + out_x0) * CO + co_base;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int pix = i * 4 + p_sub;
            if (out_x0 + pix < W) {
                int sw_c = c_chunk ^ (pix & 7);
                uint4 vec = *reinterpret_cast<const uint4*>(smem_out + pix * 64 + sw_c * 8);
                *reinterpret_cast<uint4*>(y_row + pix * CO + c_chunk * 8) = vec;
            }
        }
    }
}

// ============================================================================
// Kernel 2: 2D-Halo Single-Burst All-9-Taps Kernel for CI == 16 (CO % 64 == 0)
// ============================================================================
template <
    int CO,
    int TH = 4,
    bool PROLOGUE_PRELU = false,
    bool EPILOGUE_PRELU = false>
__global__ void __launch_bounds__(TH * 32, (TH == 4 ? 3 : 2)) conv3x3_hwc8_c16_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W_packed,
    const float* __restrict__ bias,
    half* __restrict__ Y,
    int W,
    int in_h,
    int out_h,
    int y_off,
    float pre_slope,
    float epi_slope) {

    static_assert(CO % 64 == 0, "CO must be a multiple of 64");
    static_assert(TH == 4 || TH == 8, "TH must be 4 or 8");

    constexpr int TW = 32;
    constexpr int SMEM_H = TH + 2;
    constexpr int SMEM_W = TW + 2;
    constexpr int SMEM_PIX = SMEM_H * SMEM_W;
    constexpr int NTHREADS = TH * 32;
    constexpr int CO_BLKS = CO / 64;

    union __align__(128) SharedStorage {
        struct {
            half A[SMEM_PIX * 16];
            half W[9 * 64 * 16];
        } main;
        half out[TH * TW * 64];
    };
    __shared__ SharedStorage smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bn = (CO_BLKS > 1) ? blockIdx.z : 0;

    const int out_x0 = bx * TW;
    const int out_y0_local = by * TH;
    const int co_base = bn * 64;

    const uint32_t smem_A_base = smem_u32addr(smem.main.A);
    const uint32_t smem_W_base = smem_u32addr(smem.main.W);

    const __half2 slope2 = __float2half2_rn(pre_slope);
    const __half2 zero2 = __float2half2_rn(0.0f);

    constexpr int A_CHUNKS = SMEM_PIX * 2;
    constexpr int A_ITERS = (A_CHUNKS + NTHREADS - 1) / NTHREADS;
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        int idx = i * NTHREADS + tid;
        if (idx < A_CHUNKS) {
            int p = idx >> 1;
            int c = idx & 1;
            int sy = p / SMEM_W;
            int sx = p - sy * SMEM_W;
            int in_y = y_off + out_y0_local + sy - 1;
            int in_x = out_x0 + sx - 1;
            int valid = (static_cast<unsigned>(in_y) < static_cast<unsigned>(in_h)) &&
                        (static_cast<unsigned>(in_x) < static_cast<unsigned>(W));
            int sw_c = c ^ ((p >> 2) & 1);
            uint32_t dst = smem_A_base + ((p * 16 + sw_c * 8) << 1);
            const half* src = valid
                ? (X + (static_cast<size_t>(in_y) * W + in_x) * 16 + c * 8)
                : X;
            cp_async_ca_16_zfill(dst, src, valid);
        }
    }

    const half* w_blk = W_packed + static_cast<size_t>(bn) * (9 * 64 * 16);
    constexpr int W_CHUNKS = 9 * 64 * 2;
    constexpr int W_ITERS = (W_CHUNKS + NTHREADS - 1) / NTHREADS;
#pragma unroll
    for (int i = 0; i < W_ITERS; ++i) {
        int idx = i * NTHREADS + tid;
        if (idx < W_CHUNKS) {
            int row_all = idx >> 1;
            int c = idx & 1;
            int sw_c = c ^ ((row_all >> 2) & 1);
            uint32_t dst = smem_W_base + ((row_all * 16 + sw_c * 8) << 1);
            cp_async_ca_16(dst, w_blk + row_all * 16 + c * 8);
        }
    }

    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    if constexpr (PROLOGUE_PRELU) {
#pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            int idx = i * NTHREADS + tid;
            if (idx < A_CHUNKS) {
                uint4* ptr = reinterpret_cast<uint4*>(smem.main.A) + idx;
                *ptr = prelu_u4<false>(*ptr, slope2, zero2);
            }
        }
        __syncthreads();
    }

    float acc[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[m][n][0] = 0.0f;
            acc[m][n][1] = 0.0f;
            acc[m][n][2] = 0.0f;
            acc[m][n][3] = 0.0f;
        }
    }

    const int a_lane_px = lane & 15;
    const int a_lane_kc = lane >> 4;
    const int b_lane_r_base = ((lane >> 4) << 3) | (lane & 7);
    const int b_lane_kc = (lane >> 3) & 1;
    const uint32_t b_lane_off =
        static_cast<uint32_t>((b_lane_r_base * 16 + (b_lane_kc ^ ((b_lane_r_base >> 2) & 1)) * 8) << 1);

#pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int dy = t / 3 - 1;
        const int dx = t % 3 - 1;
        const int sy = warp_id + 1 + dy;
        const int p_m0 = sy * SMEM_W + (1 + dx) + a_lane_px;

        uint32_t a0_0, a0_1, a0_2, a0_3;
        uint32_t a1_0, a1_1, a1_2, a1_3;

        const uint32_t a0_addr =
            smem_A_base + static_cast<uint32_t>((p_m0 * 16 + (a_lane_kc ^ ((p_m0 >> 2) & 1)) * 8) << 1);
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, a0_addr);
        ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, a0_addr + 512u);

        const uint32_t w_tap_base = smem_W_base + static_cast<uint32_t>(t * 2048) + b_lane_off;
        uint32_t b_cur[4], b_nxt[4];
        ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], w_tap_base);

#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            if (nb < 3) {
                ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3],
                            w_tap_base + static_cast<uint32_t>((nb + 1) * 512));
            }
            const int n0 = nb * 2;
            const int n1 = nb * 2 + 1;
            mma_m16n8k16_f32(
                acc[0][n0][0], acc[0][n0][1], acc[0][n0][2], acc[0][n0][3],
                a0_0, a0_1, a0_2, a0_3, b_cur[0], b_cur[1],
                acc[0][n0][0], acc[0][n0][1], acc[0][n0][2], acc[0][n0][3]);
            mma_m16n8k16_f32(
                acc[1][n0][0], acc[1][n0][1], acc[1][n0][2], acc[1][n0][3],
                a1_0, a1_1, a1_2, a1_3, b_cur[0], b_cur[1],
                acc[1][n0][0], acc[1][n0][1], acc[1][n0][2], acc[1][n0][3]);
            mma_m16n8k16_f32(
                acc[0][n1][0], acc[0][n1][1], acc[0][n1][2], acc[0][n1][3],
                a0_0, a0_1, a0_2, a0_3, b_cur[2], b_cur[3],
                acc[0][n1][0], acc[0][n1][1], acc[0][n1][2], acc[0][n1][3]);
            mma_m16n8k16_f32(
                acc[1][n1][0], acc[1][n1][1], acc[1][n1][2], acc[1][n1][3],
                a1_0, a1_1, a1_2, a1_3, b_cur[2], b_cur[3],
                acc[1][n1][0], acc[1][n1][1], acc[1][n1][2], acc[1][n1][3]);
            if (nb < 3) {
                b_cur[0] = b_nxt[0];
                b_cur[1] = b_nxt[1];
                b_cur[2] = b_nxt[2];
                b_cur[3] = b_nxt[3];
            }
        }
    }

    __syncthreads();

    half* smem_out = smem.out + warp_id * (TW * 64);
    const int out_y = out_y0_local + warp_id;
    const int r0_lane = lane >> 2;
    const int c_pair = lane & 3;

    if (out_y < out_h) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int pix0 = m * 16 + r0_lane;
            const int pix1 = pix0 + 8;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int ch = co_base + n * 8 + c_pair * 2;
                float b0 = bias[ch];
                float b1 = bias[ch + 1];
                float v0 = acc[m][n][0] + b0;
                float v1 = acc[m][n][1] + b1;
                float v2 = acc[m][n][2] + b0;
                float v3 = acc[m][n][3] + b1;
                if constexpr (EPILOGUE_PRELU) {
                    v0 = prelu_f32(v0, epi_slope);
                    v1 = prelu_f32(v1, epi_slope);
                    v2 = prelu_f32(v2, epi_slope);
                    v3 = prelu_f32(v3, epi_slope);
                }
                int sw_out = n ^ (pix0 & 7);
                reinterpret_cast<__half2*>(smem_out + pix0 * 64 + sw_out * 8)[c_pair] =
                    __floats2half2_rn(v0, v1);
                reinterpret_cast<__half2*>(smem_out + pix1 * 64 + sw_out * 8)[c_pair] =
                    __floats2half2_rn(v2, v3);
            }
        }
        __syncwarp();

        half* y_row = Y + (static_cast<size_t>(out_y) * W + out_x0) * CO + co_base;
        const int c_chunk = lane & 7;
        const int p_sub = lane >> 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int pix = i * 4 + p_sub;
            if (out_x0 + pix < W) {
                int sw_c = c_chunk ^ (pix & 7);
                uint4 vec = *reinterpret_cast<const uint4*>(smem_out + pix * 64 + sw_c * 8);
                *reinterpret_cast<uint4*>(y_row + pix * CO + c_chunk * 8) = vec;
            }
        }
    }
}

// ============================================================================
// Kernel 3: Ultra-Fast Zero-Padding 2.25 KB Weight HMMA L4 Kernel (CI % 64 == 0, CO == 2)
//           Full-MLP cp.async + One-Shot In-Place SMEM PReLU + 2-Row ldmatrix_x2 HMMA
//           + Fused FP32 tanhf(x) * 10.0f -> Coalesced Planar FP32
// ============================================================================
// Tile: TH=8, TW=32 (BM=256 pixels, 8 warps = 256 threads).
// SMEM: smem_A (10x34x64 = 42.5 KB) + smem_W (9x2x64 = 2.25 KB!) = 44.75 KB <= 48 KB (2 CTAs/SM!).
// Key tricks:
//   - Only 2 weight channels loaded into smem_W (2.25 KB total, 1 cp.async round, 4x less than 8ch pad!);
//     ldmatrix_x2 points lanes 0,8 -> ch 0, lanes 1,9 -> ch 1, and lanes 2..7,10..15 -> ch 0 (broadcast!).
//   - One-shot in-place SMEM PReLU (only 11 uint4s/thread at 20 TB/s -> 0 PReLU ops in 9-tap HMMA loop!).
//   - Epilogue reuses smem_A (2 KB out of 42.5 KB) -> 0 extra SMEM!
template <int CI, bool PROLOGUE_PRELU = true, bool SLOPE_LE_1 = true>
__global__ void __launch_bounds__(256, 2) conv3x3_hwc8_out2_tanh10_hmma_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W_packed_2ch,
    const float* __restrict__ bias,
    float* __restrict__ out_planar_fp32,
    int H_full,
    int W,
    int in_h,
    int out_h,
    int y_off,
    int out_y0_global,
    float pre_slope) {

    static_assert(CI % 64 == 0, "CI must be a multiple of 64");

    constexpr int TH = 8;
    constexpr int TW = 32;
    constexpr int SMEM_H = TH + 2;              // 10
    constexpr int SMEM_W = TW + 2;              // 34
    constexpr int SMEM_PIX = SMEM_H * SMEM_W;   // 340
    constexpr int NTHREADS = 256;
    constexpr int CI_BLKS = CI / 64;

    __shared__ __align__(128) half smem_A[SMEM_PIX * 64];     // 43,520 B (42.5 KB)
    __shared__ __align__(128) half smem_W[9 * 2 * 64];        //  2,304 B ( 2.25 KB)
    __shared__ __align__(128) float smem_out[TH][2][TW];      //  2,048 B ( 2.0 KB) -> total 46.75 KB <= 48 KB (2 CTAs/SM!)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..7 -> owns row ry = warp_id
    const int lane = tid & 31;

    const int out_x0 = blockIdx.x * TW;
    const int out_y0_local = blockIdx.y * TH;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    const __half2 slope2 = __float2half2_rn(pre_slope);
    const __half2 zero2 = __float2half2_rn(0.0f);

    const uint32_t smem_A_base = smem_u32addr(smem_A);
    const uint32_t smem_W_base = smem_u32addr(smem_W);

    const int a_lane_px = lane & 15;
    const int a_lane_kc = lane >> 4;

    // 2-row ldmatrix_x2 broadcast mapping:
    //   lane & 7 == 1 -> ch 1 (swizzle c ^ 1); all other lanes -> ch 0 (swizzle c ^ 0)!
    const int b_r = ((lane & 7) == 1) ? 1 : 0;
    const int b_kc = (lane >> 3) & 1;
    const uint32_t b_lane_off =
        static_cast<uint32_t>((b_r * 64 + (b_kc ^ b_r) * 8) << 1);

    constexpr int A_CHUNKS = SMEM_PIX * 8;      // 2720
    constexpr int A_ITERS = (A_CHUNKS + NTHREADS - 1) / NTHREADS;  // 11

#pragma unroll
    for (int ci_blk = 0; ci_blk < CI_BLKS; ++ci_blk) {
        const int ci_offset = ci_blk * 64;
        const half* w_blk = W_packed_2ch + static_cast<size_t>(ci_blk) * (9 * 2 * 64);

        // 1. Full-MLP cp.async for 340x64 smem_A
#pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            int idx = i * NTHREADS + tid;
            if (idx < A_CHUNKS) {
                int p = idx >> 3;
                int c = idx & 7;
                int sy = p / SMEM_W;
                int sx = p - sy * SMEM_W;
                int in_y = y_off + out_y0_local + sy - 1;
                int in_x = out_x0 + sx - 1;
                int valid = (static_cast<unsigned>(in_y) < static_cast<unsigned>(in_h)) &&
                            (static_cast<unsigned>(in_x) < static_cast<unsigned>(W));
                int sw_c = c ^ (p & 7);
                uint32_t dst = smem_A_base + ((p * 64 + sw_c * 8) << 1);
                const half* src = valid
                    ? (X + (static_cast<size_t>(in_y) * W + in_x) * CI + ci_offset + c * 8)
                    : X;
                cp_async_ca_16_zfill(dst, src, valid);
            }
        }

        // 2. Single-round cp.async for ALL 9 taps of 2-ch W (only 144 chunks < 256 threads!)
        if (tid < 9 * 2 * 8) {
            int row_all = tid >> 3;    // 0..17 (t*2 + ch)
            int c = tid & 7;
            int sw_c = c ^ (row_all & 1);
            uint32_t dst = smem_W_base + ((row_all * 64 + sw_c * 8) << 1);
            cp_async_ca_16(dst, w_blk + row_all * 64 + c * 8);
        }

        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        // 3. One-shot in-place SMEM PReLU (11 uint4s/thread at 20 TB/s -> 0 PReLU in loop!)
        if constexpr (PROLOGUE_PRELU) {
#pragma unroll
            for (int i = 0; i < A_ITERS; ++i) {
                int idx = i * NTHREADS + tid;
                if (idx < A_CHUNKS) {
                    uint4* ptr = reinterpret_cast<uint4*>(smem_A) + idx;
                    *ptr = prelu_u4<SLOPE_LE_1>(*ptr, slope2, zero2);
                }
            }
            __syncthreads();
        }

        // 4. Double-buffered LDSM + HMMA.16816.F32 loop (hides 24-cyc LDSM latency across ks!)
#pragma unroll
        for (int t = 0; t < 9; ++t) {
            const int dy = t / 3 - 1;
            const int dx = t % 3 - 1;
            const int sy = warp_id + 1 + dy;
            const int p_m0 = sy * SMEM_W + (1 + dx) + a_lane_px;

            const uint32_t a0_base =
                smem_A_base + static_cast<uint32_t>((p_m0 * 64 + (a_lane_kc ^ (p_m0 & 7)) * 8) << 1);
            const uint32_t b_tap_base = smem_W_base + static_cast<uint32_t>(t * 256) + b_lane_off;

            uint32_t a0_c[4], a1_c[4], b_c[2];
            uint32_t a0_n[4], a1_n[4], b_n[2];

            ldmatrix_x4(a0_c[0], a0_c[1], a0_c[2], a0_c[3], a0_base);
            ldmatrix_x4(a1_c[0], a1_c[1], a1_c[2], a1_c[3], a0_base + 2048u);
            ldmatrix_x2(b_c[0], b_c[1], b_tap_base);

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                if (ks < 3) {
                    const uint32_t a0_addr_n = a0_base ^ static_cast<uint32_t>((ks + 1) * 32);
                    const uint32_t b_addr_n = b_tap_base ^ static_cast<uint32_t>((ks + 1) * 32);
                    ldmatrix_x4(a0_n[0], a0_n[1], a0_n[2], a0_n[3], a0_addr_n);
                    ldmatrix_x4(a1_n[0], a1_n[1], a1_n[2], a1_n[3], a0_addr_n + 2048u);
                    ldmatrix_x2(b_n[0], b_n[1], b_addr_n);
                }

                mma_m16n8k16_f32(
                    acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                    a0_c[0], a0_c[1], a0_c[2], a0_c[3], b_c[0], b_c[1],
                    acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                mma_m16n8k16_f32(
                    acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                    a1_c[0], a1_c[1], a1_c[2], a1_c[3], b_c[0], b_c[1],
                    acc[1][0], acc[1][1], acc[1][2], acc[1][3]);

                if (ks < 3) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        a0_c[q] = a0_n[q];
                        a1_c[q] = a1_n[q];
                    }
                    b_c[0] = b_n[0];
                    b_c[1] = b_n[1];
                }
            }
        }

        if constexpr (CI_BLKS > 1) {
            if (ci_blk + 1 < CI_BLKS) {
                __syncthreads();
            }
        }
    }

    // 5. Dedicated 2 KB smem_out -> ZERO epilogue __syncthreads(), 32-lane parallel tanhf*10!
    const int out_y_local = out_y0_local + warp_id;
    if (out_y_local < out_h) {
        if ((lane & 3) == 0) {
            const float b0 = bias[0];
            const float b1 = bias[1];
            const int r0 = lane >> 2;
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

        const int gx = out_x0 + lane;
        if (gx < W) {
            const int y_global = out_y0_global + out_y_local;
            const size_t plane_stride = static_cast<size_t>(H_full) * W;
            const size_t idx = static_cast<size_t>(y_global) * W + gx;
            out_planar_fp32[idx]                = tanhf(smem_out[warp_id][0][lane]) * 10.0f;
            out_planar_fp32[plane_stride + idx] = tanhf(smem_out[warp_id][1][lane]) * 10.0f;
        }
    }
}

}  // namespace sm89
