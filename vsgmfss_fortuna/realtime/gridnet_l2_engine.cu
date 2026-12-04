// ============================================================================
// GMFSS Base Phase C Zero-TRT 3-Stage L2-Banded GridNet SM89 CUDA Engine
// ============================================================================
// Architecture (Locked Blueprint #390 + Critic Sign-Off #450):
//   - 100% Zero-TRT, Zero-Triton, strict FP16->FP32 Tensor Core (HMMA.16816.F32)
//   - 0 HMMA16, 0 QMMA, 0B register spill, 0 LDL/STL, 0 hot-loop CALL
//   - Best-per-shape SM89 kernels:
//       1) sm89_winograd_f2x2.cuh (V4-BN64H2) for joined CI=2*CO layers (128->64, 256->128)
//       2) 3-stage cp.async BK=64 Direct 3x3 IGEMM (BN=64 2-CTA/SM, BN=128 1x-X, BM=256 0.5x-W)
//       3) Permanent-18KB-SMEM-W Conv3x3 c16->64 for residual_model_head.1 (no wasted head.0 PWN!)
//       4) Banded BK=64 Stride-2 IGEMM for downsample_model_{10,11,20,21}.1 (fused pre+post PReLU)
//       5) V6 Q-Aligned 2D-Halo Deconv4x4 s=2 p=1 for upsample_model_{14,15,04,05}.1 (fused pre+post PReLU)
//   - 3-Stage L2-Banded Schedule (< 35 MiB peak L2 working set, 0.0 bitwise band-seam diff):
//       Stage 1 : Row 0 Enc + Banded Proj L1 (B1=8, 68r/band, dual-write X01)
//       Stage 2A: Row 1 Enc + Banded Proj L2 (B2=4, 68r/band, dual-write X11)
//       Stage 2B: Row 2 Full (B=1, 136x240, 0% halo, 23.9 MiB ping-pong)
//       Stage 2C: Row 1 Dec (B2=4, 68r/band, dual-write X14, write X15)
//       Stage 3 : Row 0 Dec + tail_prefix -> chained directly into tail_yuv_fused Stage 1 (B3=6/9)
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "sm89_winograd_f2x2.cuh"

namespace gnet {

// ============================================================================
// Common SM89 PTX Primitives
// ============================================================================
__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr, int valid) {
    int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_ca_16(uint32_t smem_addr, const void* gmem_ptr, int valid) {
    int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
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
__device__ __forceinline__ uint32_t prelu_h2_le1_u32(uint32_t packed, __half2 slope2) {
    __half2 x = *reinterpret_cast<const __half2*>(&packed);
    __half2 y = __hmax2(x, __hmul2(x, slope2));
    return *reinterpret_cast<const uint32_t*>(&y);
}
__device__ __forceinline__ uint4 prelu_u4_le1(uint4 v, __half2 slope2) {
    v.x = prelu_h2_le1_u32(v.x, slope2);
    v.y = prelu_h2_le1_u32(v.y, slope2);
    v.z = prelu_h2_le1_u32(v.z, slope2);
    v.w = prelu_h2_le1_u32(v.w, slope2);
    return v;
}
__device__ __forceinline__ float prelu_f32_le1(float v, float slope) {
    return fmaxf(v, v * slope);
}
template <int BK>
__device__ __forceinline__ uint32_t swizzle_off(int r, int c) {
    if constexpr (BK == 32) {
        return static_cast<uint32_t>(((r << 2) | (c ^ ((r >> 1) & 3))) << 4);
    } else {
        static_assert(BK == 64, "BK must be 32 or 64");
        return static_cast<uint32_t>(((r << 3) | (c ^ (r & 7))) << 4);
    }
}

// ============================================================================
// Kernel 1: Conv3x3 c16->64 for residual_model_head.1 (Permanent 18 KB smem_B!)
//   - TH=8, TW=32 (BM=256), BN=64, BK=16, 128T (4x1 warps), 2 CTAs/SM!
//   - Weight layout: [9, 64, 16] FP16 (18,432 B) loaded ONCE into smem_B!
//   - Epilogue: Bias + PReLU(head.2), 36,864 B dyn SMEM -> 2 CTAs/SM!
// ============================================================================
template <bool PRE_PRELU>
__global__ void __launch_bounds__(128, 2)
conv3x3_head_c16_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ w_in,
    const float* __restrict__ bias,
    __half* __restrict__ out,
    int W_DIM,
    int y_out_lo,
    int y_out_hi,
    int y_out_base,
    int y_in_base,
    int y_in_valid_lo,
    int y_in_valid_hi,
    float slope_in,
    float slope_out
) {
    constexpr int TH = 8, TW = 32, BN = 64, BK = 16;
    constexpr int PH = TH + 2, PW = TW + 2, PATCH_PX = PH * PW; // 10*34 = 340
    constexpr int NTHREADS = 128;
    constexpr int B_BYTES = 9 * BN * BK * 2;        // 18,432 B
    constexpr int OUT_STRIDE = BN + 8;              // 72 -> 256*72*2 = 36,864 B

    extern __shared__ __align__(128) char smem_raw[];
    __half* smem_B = reinterpret_cast<__half*>(smem_raw);
    __half* smem_A = reinterpret_cast<__half*>(smem_raw + B_BYTES);
    __half* smem_out = reinterpret_cast<__half*>(smem_raw);

    const uint32_t smem_B_addr = smem_u32(smem_B);
    const uint32_t smem_A_addr = smem_u32(smem_A);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..3 (wm = 0..3, each warp owns 2 rows x 32 cols = 64 px)
    const int lane = tid & 31;

    const int ox_tile = blockIdx.x * TW;
    const int oy_tile = y_out_lo + blockIdx.y * TH;
    if (oy_tile >= y_out_hi) return;

    // 1. Load entire 18 KB weight [9, 64, 16] (1,152 uint4s = 9/thread) + 10.88 KB X patch (680 uint4s = 6/thread)
    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        int row = tid >> 1, ck = tid & 1;
        uint32_t s_off = static_cast<uint32_t>(tap * 2048 + ((row * 2 + (ck ^ ((row >> 2) & 1))) << 4));
        cp_async_ca_16_full(smem_B_addr + s_off, w_in + (tap * 64 + row) * 16 + (ck << 3));
    }
    #pragma unroll
    for (int it = 0; it < 6; ++it) {
        int idx = it * NTHREADS + tid;
        if (idx < PATCH_PX * 2) {
            int p = idx >> 1, ck = idx & 1;
            int py = p / PW, px = p - py * PW;
            int iy = oy_tile + py - 1, ix = ox_tile + px - 1;
            int ok = (iy >= y_in_valid_lo && iy < y_in_valid_hi && ix >= 0 && ix < W_DIM);
            uint32_t s_off = static_cast<uint32_t>((p * 2 + (ck ^ ((p >> 2) & 1))) << 4);
            const __half* src = ok ? (x_in + (static_cast<size_t>(iy - y_in_base) * W_DIM + ix) * 16 + (ck << 3)) : x_in;
            cp_async_cg_16(smem_A_addr + s_off, src, ok);
        }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    if constexpr (PRE_PRELU) {
        const __half2 sl_in2 = __float2half2_rn(slope_in);
        uint4* a_u4 = reinterpret_cast<uint4*>(smem_A);
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            int idx = it * NTHREADS + tid;
            if (idx < PATCH_PX * 2) a_u4[idx] = prelu_u4_le1(a_u4[idx], sl_in2);
        }
        __syncthreads();
    }

    float acc[4][8][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int a_lr = lane & 15, a_lck = lane >> 4;
    const int b_lr = ((lane >> 4) << 3) | (lane & 7), b_lck = (lane >> 3) & 1;
    uint32_t b_off[4];
    #pragma unroll
    for (int np = 0; np < 4; ++np) {
        int rb = np * 16 + b_lr;
        b_off[np] = static_cast<uint32_t>((rb * 2 + (b_lck ^ ((rb >> 2) & 1))) << 4);
    }

    #pragma unroll 1
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const uint32_t b_tap_base = smem_B_addr + static_cast<uint32_t>((ky * 3 + kx) * 2048);
            uint32_t b_reg[4][4];
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                ldmatrix_x4(b_reg[np][0], b_reg[np][1], b_reg[np][2], b_reg[np][3], b_tap_base + b_off[np]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int py = warp_id * 2 + (mi >> 1) + ky;
                int px = (mi & 1) * 16 + a_lr + kx;
                int p = py * PW + px;
                uint32_t a[4];
                ldmatrix_x4(a[0], a[1], a[2], a[3], smem_A_addr + static_cast<uint32_t>((p * 2 + (a_lck ^ ((p >> 2) & 1))) << 4));
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    mma_m16n8k16_f32(acc[mi][np*2  ][0], acc[mi][np*2  ][1], acc[mi][np*2  ][2], acc[mi][np*2  ][3], a[0], a[1], a[2], a[3], b_reg[np][0], b_reg[np][1]);
                    mma_m16n8k16_f32(acc[mi][np*2+1][0], acc[mi][np*2+1][1], acc[mi][np*2+1][2], acc[mi][np*2+1][3], a[0], a[1], a[2], a[3], b_reg[np][2], b_reg[np][3]);
                }
            }
        }
    }

    __syncthreads();
    const int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int col = ni * 8 + t * 2;
        float b0 = bias[col], b1 = bias[col + 1];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int m0 = warp_id * 64 + mi * 16 + g, m1 = m0 + 8;
            float v0 = prelu_f32_le1(acc[mi][ni][0] + b0, slope_out);
            float v1 = prelu_f32_le1(acc[mi][ni][1] + b1, slope_out);
            float v2 = prelu_f32_le1(acc[mi][ni][2] + b0, slope_out);
            float v3 = prelu_f32_le1(acc[mi][ni][3] + b1, slope_out);
            *reinterpret_cast<__half2*>(smem_out + m0 * OUT_STRIDE + col) = __floats2half2_rn(v0, v1);
            *reinterpret_cast<__half2*>(smem_out + m1 * OUT_STRIDE + col) = __floats2half2_rn(v2, v3);
        }
    }
    __syncthreads();

    // 256 px * 8 uint4s = 2048 uint4s -> 16 reps/thread!
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        int idx = it * NTHREADS + tid;
        int m = idx >> 3, c8 = idx & 7;
        // m layout: warp_id*64 + mi*16 + r -> row = (m >> 5), col = (m & 31)
        int ty = m >> 5, tx = m & 31;
        int oy = oy_tile + ty;
        int ox = ox_tile + tx;
        if (oy < y_out_hi && ox < W_DIM) {
            *reinterpret_cast<uint4*>(out + (static_cast<size_t>(oy - y_out_base) * W_DIM + ox) * 64 + (c8 << 3)) =
                *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + (c8 << 3));
        }
    }
}

// ============================================================================
// Kernel 2: SM89 BK=32 2D-Halo 3-CTA/SM Stride-1 Conv (12 warps/SM, ~125 TF!)
//   - TH=8, TW=16 (BM=128), BN=64, BK=32, 128T (2x2), MIN_BLOCKS=3
//   - Double-buffered A_smem (23,040 B) + Double-buffered B_smem (8,192 B) = 31,232 B
//     (32,768 B when ADD_SKIP=true for zero-bank-conflict FP32 coalesced 128-bit skip epilogue!)
//   - Zero-stall continuous cp.async pipeline overlapping next A_smem with tap=8 MMAs!
//   - Weight layout: [(CI/32)*9, CO, 32] FP16 (shared with conv3x3_s2_bk32_kernel!)
//   - Zero-Concat 2-ptr joined input (X0[CI0] + X1[CI1]) + fused Pre/Post PReLU + Dual-Out!
// ============================================================================
constexpr int SMEM_S1_3CTA      = 31232;
constexpr int SMEM_S1_4CTA      = 24576;
constexpr int SMEM_S2_BK16_HALO = 24192;
constexpr int SMEM_DECONV_4CTA  = 22144;

template <bool IS_JOINED, bool PRE_PRELU, bool ADD_SKIP, bool POST_PRELU, bool DUAL_OUT>
__global__ void __launch_bounds__(128, 3)
conv3x3_s1_bk32_halo_kernel(
    const __half* __restrict__ x0_in,
    const __half* __restrict__ x1_in,
    const __half* __restrict__ w_in,
    const float* __restrict__ bias,
    const __half* __restrict__ skip_in,
    __half* __restrict__ out_band,
    __half* __restrict__ out_full,
    int W_DIM,
    int CI0,
    int CI1,
    int CO,
    int y_out_lo,
    int y_out_hi,
    int y_out_base,
    int y_in_base0,
    int y_in_base1,
    int y_in_valid_lo,
    int y_in_valid_hi,
    int y_skip_base,
    int y_core_lo,
    int y_core_hi,
    float slope_in,
    float slope_out,
    int sw_shift
) {
    constexpr int TH = 8, TW = 16, BM = 128, BN = 64, BK = 32;
    constexpr int H_HALO = TH + 2, W_HALO = TW + 2, HALO_PIX = H_HALO * W_HALO; // 10*18 = 180
    constexpr int IM_TILES = 4, BT = 128;
    constexpr int A_CHUNKS = HALO_PIX * 4;           // 720 uint4s
    constexpr int A_ITERS = (A_CHUNKS + BT - 1) / BT; // 6
    constexpr size_t A_STAGE_BYTES = HALO_PIX * BK * sizeof(__half); // 11,520 B
    constexpr size_t B_STAGE_BYTES = BN * BK * sizeof(__half);       //  4,096 B
    constexpr uint32_t ROW_BYTES = W_HALO * BK * sizeof(__half);     //  1,152 B

    extern __shared__ __align__(128) char smem_raw[];
    __half* A_smem = reinterpret_cast<__half*>(smem_raw);
    __half* B_smem = reinterpret_cast<__half*>(smem_raw + 2 * A_STAGE_BYTES);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id >> 1;
    const int wn = warp_id & 1;

    const int co_base = static_cast<int>(blockIdx.x) * BN;
    const int ox_tile = static_cast<int>(blockIdx.y >> sw_shift) * TW;
    const int oy_tile = y_out_lo + static_cast<int>((blockIdx.z << sw_shift) | (blockIdx.y & ((1u << sw_shift) - 1u))) * TH;
    if (oy_tile >= y_out_hi) return;

    const int ci0_blks = CI0 >> 5;
    const int ci_blks = (CI0 + (IS_JOINED ? CI1 : 0)) >> 5;

    const int a_vec = tid & 3;
    int32_t a_pix0[A_ITERS];
    uint32_t a_smem_off[A_ITERS];
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        const int idx = tid + it * BT;
        if (idx < A_CHUNKS) {
            const int p = idx >> 2;
            const int hy = p / W_HALO;
            const int hx = p - hy * W_HALO;
            const int iy = oy_tile + hy - 1;
            const int ix = ox_tile + hx - 1;
            const bool valid = (iy >= y_in_valid_lo && iy < y_in_valid_hi && ix >= 0 && ix < W_DIM);
            a_pix0[it] = valid ? ((iy - y_in_base0) * W_DIM + ix) : -1;
            const int sw_vec = a_vec ^ ((hx >> 1) & 3);
            a_smem_off[it] = static_cast<uint32_t>((p * BK + sw_vec * 8) * sizeof(__half));
        } else {
            a_pix0[it] = -1;
            a_smem_off[it] = 0u;
        }
    }
    const int32_t pix_delta_1 = (y_in_base0 - y_in_base1) * W_DIM;

    const int b_row0 = tid >> 2;
    const int b_row1 = b_row0 + 32;
    const int b_vec = tid & 3;
    const uint32_t b_smem_off0 = static_cast<uint32_t>((b_row0 * BK + (b_vec ^ ((b_row0 >> 1) & 3)) * 8) * sizeof(__half));
    const uint32_t b_smem_off1 = static_cast<uint32_t>((b_row1 * BK + (b_vec ^ ((b_row1 >> 1) & 3)) * 8) * sizeof(__half));
    const __half* W_ptr0 = w_in + static_cast<size_t>(co_base + b_row0) * BK + b_vec * 8;
    const __half* W_ptr1 = w_in + static_cast<size_t>(co_base + b_row1) * BK + b_vec * 8;
    const int32_t w_kt_stride = CO * BK;

    const uint32_t A_base_saddr = smem_u32(A_smem);
    const uint32_t B_base_saddr = smem_u32(B_smem);

    auto load_B = [&](int b_stage) {
        const uint32_t b_stage_saddr = B_base_saddr + static_cast<uint32_t>(b_stage * B_STAGE_BYTES);
        cp_async_ca_16_full(b_stage_saddr + b_smem_off0, W_ptr0);
        cp_async_ca_16_full(b_stage_saddr + b_smem_off1, W_ptr1);
        W_ptr0 += w_kt_stride;
        W_ptr1 += w_kt_stride;
    };

    auto load_A_slice = [&](int next_ci, int it) {
        const int idx = tid + it * BT;
        if (idx < A_CHUNKS) {
            const bool use_x1 = IS_JOINED && (next_ci >= ci0_blks);
            const __half* x_src = use_x1 ? x1_in : x0_in;
            const int stride_c = use_x1 ? CI1 : CI0;
            const int c_off = ((use_x1 ? (next_ci - ci0_blks) : next_ci) << 5) + a_vec * 8;
            const int32_t p_delta = use_x1 ? pix_delta_1 : 0;
            const uint32_t a_stage_saddr = A_base_saddr + static_cast<uint32_t>((next_ci & 1) * A_STAGE_BYTES);
            const int32_t p0 = a_pix0[it];
            const int valid = (p0 >= 0);
            const __half* src = valid ? (x_src + static_cast<size_t>(p0 + p_delta) * stride_c + c_off) : x_src;
            cp_async_cg_16(a_stage_saddr + a_smem_off[it], src, valid);
        }
    };

    const int oy_base = wm * IM_TILES;
    uint32_t a_ldm_kx[3];
    #pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
        const int hx = (lane & 15) + kx;
        const int v0 = (lane >> 4) ^ ((hx >> 1) & 3);
        const int p0 = oy_base * W_HALO + hx;
        a_ldm_kx[kx] = static_cast<uint32_t>((p0 * BK + v0 * 8) * sizeof(__half));
    }

    const int b_r0 = wn * 32 + ((lane >> 4) * 8) + (lane & 7);
    const int b_v0 = ((lane >> 3) & 1) ^ ((b_r0 >> 1) & 3);
    const uint32_t b_ldm_base = static_cast<uint32_t>((b_r0 * BK + b_v0 * 8) * sizeof(__half));
    const __half2 slope_in2 = __float2half2_rn(slope_in);

    // Prologue: load A[0] and B[0]
    load_B(0);
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        load_A_slice(0, it);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float acc_f[IM_TILES][4][4];
    #pragma unroll
    for (int im = 0; im < IM_TILES; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc_f[im][in][0] = acc_f[im][in][1] = acc_f[im][in][2] = acc_f[im][in][3] = 0.0f;

    int kt = 0;
    #pragma unroll 1
    for (int ci_blk = 0; ci_blk < ci_blks; ++ci_blk) {
        if constexpr (PRE_PRELU) {
            uint4* a_u4 = reinterpret_cast<uint4*>(A_smem + (ci_blk & 1) * (HALO_PIX * BK));
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                const int idx = tid + it * BT;
                if (idx < A_CHUNKS) a_u4[idx] = prelu_u4_le1(a_u4[idx], slope_in2);
            }
            __syncthreads();
        }
        const uint32_t a_rd_base = A_base_saddr + static_cast<uint32_t>((ci_blk & 1) * A_STAGE_BYTES);
        const bool has_next_ci = (ci_blk + 1 < ci_blks);

        // Spread A[ci_blk + 1] across taps 0..5 (1 cp.async/tap instead of 6 at tap 8!)
        #pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int ky = tap / 3;
            const int kx = tap - ky * 3;
            const int b_rd = kt & 1;
            const bool has_next_kt = (tap < 8) || has_next_ci;
            if (has_next_kt) {
                load_B(b_rd ^ 1);
                if (tap < A_ITERS && has_next_ci) {
                    load_A_slice(ci_blk + 1, tap);
                }
                cp_async_commit();
            }

            const uint32_t b_rd_base = B_base_saddr + static_cast<uint32_t>(b_rd * B_STAGE_BYTES);

            uint32_t b_frag[2][4][2];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                ldmatrix_x4(b_frag[0][2 * p][0], b_frag[0][2 * p][1],
                            b_frag[0][2 * p + 1][0], b_frag[0][2 * p + 1][1],
                            b_rd_base + b_ldm_base + static_cast<uint32_t>(p * 1024));
            }

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                if (ks == 0) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        ldmatrix_x4(b_frag[1][2 * p][0], b_frag[1][2 * p][1],
                                    b_frag[1][2 * p + 1][0], b_frag[1][2 * p + 1][1],
                                    b_rd_base + (b_ldm_base ^ 32u) + static_cast<uint32_t>(p * 1024));
                    }
                }
                const uint32_t a_ks_base = a_rd_base + (a_ldm_kx[kx] ^ (ks ? 32u : 0u)) + static_cast<uint32_t>(ky * ROW_BYTES);

                uint32_t a_frag[IM_TILES][4];
                #pragma unroll
                for (int im = 0; im < IM_TILES; ++im) {
                    ldmatrix_x4(a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                                a_ks_base + static_cast<uint32_t>(im * ROW_BYTES));
                }
                #pragma unroll
                for (int im = 0; im < IM_TILES; ++im) {
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        mma_m16n8k16_f32(
                            acc_f[im][in][0], acc_f[im][in][1], acc_f[im][in][2], acc_f[im][in][3],
                            a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                            b_frag[ks][in][0], b_frag[ks][in][1]);
                    }
                }
            }

            if (has_next_kt) {
                cp_async_wait<0>();
            }
            ++kt;
            __syncthreads();
        }
    }

    constexpr int OUT_STRIDE = BN + 8; // 72 -> 128*72*2 = 18,432 B <= 31,232 B!
    __half* smem_out = reinterpret_cast<__half*>(smem_raw);
    const int grp = lane >> 2;
    const int col_in = (lane & 3) * 2;

    if constexpr (ADD_SKIP) {
        // Coalesced 128-bit cp.async.cg of FP16 skip into smem_out (18,432 B, HALF the SMEM of FP32!)
        const uint32_t out_saddr = smem_u32(smem_out);
        #pragma unroll
        for (int idx = tid; idx < BM * 8; idx += BT) {
            const int m = idx >> 3, c8 = idx & 7;
            const int oy = oy_tile + (m >> 4), ox = ox_tile + (m & 15);
            const int ok = (oy < y_out_hi && ox < W_DIM);
            const __half* sptr = ok
                ? (skip_in + (static_cast<size_t>(oy - y_skip_base) * W_DIM + ox) * CO + co_base + (c8 << 3))
                : skip_in;
            cp_async_cg_16(out_saddr + static_cast<uint32_t>((m * OUT_STRIDE + (c8 << 3)) * 2), sptr, ok);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = wn * 32 + in * 8 + col_in;
        const float b0 = __ldg(bias + co_base + c0);
        const float b1 = __ldg(bias + co_base + c0 + 1);
        #pragma unroll
        for (int im = 0; im < IM_TILES; ++im) {
            const int r0 = (oy_base + im) * 16 + grp;
            const int r1 = r0 + 8;
            float v0 = acc_f[im][in][0] + b0, v1 = acc_f[im][in][1] + b1;
            float v2 = acc_f[im][in][2] + b0, v3 = acc_f[im][in][3] + b1;
            if constexpr (ADD_SKIP) {
                float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(smem_out + r0 * OUT_STRIDE + c0));
                float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(smem_out + r1 * OUT_STRIDE + c0));
                v0 += s0.x; v1 += s0.y;
                v2 += s1.x; v3 += s1.y;
            }
            if constexpr (POST_PRELU) {
                v0 = prelu_f32_le1(v0, slope_out); v1 = prelu_f32_le1(v1, slope_out);
                v2 = prelu_f32_le1(v2, slope_out); v3 = prelu_f32_le1(v3, slope_out);
            }
            *reinterpret_cast<__half2*>(smem_out + r0 * OUT_STRIDE + c0) = __floats2half2_rn(v0, v1);
            *reinterpret_cast<__half2*>(smem_out + r1 * OUT_STRIDE + c0) = __floats2half2_rn(v2, v3);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < BM * 8; idx += BT) {
        const int m = idx >> 3;
        const int c8 = idx & 7;
        const int oy = oy_tile + (m >> 4);
        const int ox = ox_tile + (m & 15);
        if (oy < y_out_hi && ox < W_DIM) {
            uint4 val = *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + (c8 << 3));
            *reinterpret_cast<uint4*>(
                out_band + (static_cast<size_t>(oy - y_out_base) * W_DIM + ox) * CO + co_base + (c8 << 3)) = val;
            if constexpr (DUAL_OUT) {
                if (oy >= y_core_lo && oy < y_core_hi) {
                    *reinterpret_cast<uint4*>(
                        out_full + (static_cast<size_t>(oy) * W_DIM + ox) * CO + co_base + (c8 << 3)) = val;
                }
            }
        }
    }
}

// ============================================================================
// Kernel 2B: SM89 4-CTA/SM (16 warps/SM!) BK=32 1-Stage-A + 3-Stage-B Stride-1 Conv
//   - 23,808 B SMEM (11,520 B A + 12,288 B B), <=128 regs, 0B spill!
//   - cp_async_wait<1>() on B eliminates B sync stalls; 4 CTAs/SM hides A reload!
//   - Optimal on R0 128->64 (head1.1, X04, X05: 588.8 us) & R2 384->192 (head3.1, X20, X21: 325.5 us)!
// ============================================================================
template <bool IS_JOINED, bool PRE_PRELU, bool ADD_SKIP, bool POST_PRELU>
__global__ void __launch_bounds__(128, 4)
conv3x3_s1_bk32_4cta_kernel(
    const __half* __restrict__ x0_in,
    const __half* __restrict__ x1_in,
    const __half* __restrict__ w_in,
    const float* __restrict__ bias,
    const __half* __restrict__ skip_in,
    __half* __restrict__ out_band,
    int W_DIM, int CI0, int CI1, int CO,
    int y_out_lo, int y_out_hi, int y_out_base,
    int y_in_base0, int y_in_base1, int y_in_valid_lo, int y_in_valid_hi,
    int y_skip_base, float slope_in, float slope_out, int sw_shift
) {
    constexpr int TH = 8, TW = 16, BM = 128, BN = 64, BK = 32;
    constexpr int H_HALO = TH + 2, W_HALO = TW + 2, HALO_PIX = H_HALO * W_HALO;
    constexpr int IM_TILES = 4, BT = 128, A_CHUNKS = HALO_PIX * 4, A_ITERS = 6;
    constexpr size_t A_STAGE_BYTES = HALO_PIX * BK * sizeof(__half); // 11,520 B
    constexpr size_t B_STAGE_BYTES = BN * BK * sizeof(__half);       //  4,096 B
    constexpr uint32_t ROW_BYTES = W_HALO * BK * sizeof(__half);     //  1,152 B
    constexpr int OUT_STRIDE = BN + 8;

    extern __shared__ __align__(128) char smem_raw[];
    __half* A_smem = reinterpret_cast<__half*>(smem_raw);
    uint32_t* smem_pix = reinterpret_cast<uint32_t*>(smem_raw + A_STAGE_BYTES + 3 * B_STAGE_BYTES); // 720 B -> total 24,528 B <= 24 KB (4 CTAs/SM!)

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int wm = warp_id >> 1, wn = warp_id & 1;

    {
        const int ox_tile0 = static_cast<int>(blockIdx.y >> sw_shift) * TW;
        const int oy_tile0 = y_out_lo + static_cast<int>((blockIdx.z << sw_shift) | (blockIdx.y & ((1u << sw_shift) - 1u))) * TH;
        if (oy_tile0 >= y_out_hi) return;
        // Precompute all 180 halo pixel offsets & swizzle parities ONCE in 720 B tail SMEM (fits 24 KB = true 4 CTAs/SM!)
        for (int p = tid; p < HALO_PIX; p += BT) {
            const uint32_t up = static_cast<uint32_t>(p);
            const uint32_t hy = (up * 3641u) >> 16, hx = up - hy * 18u;
            const int iy = oy_tile0 + static_cast<int>(hy) - 1, ix = ox_tile0 + static_cast<int>(hx) - 1;
            const bool ok = (iy >= y_in_valid_lo && iy < y_in_valid_hi && ix >= 0 && ix < W_DIM);
            const uint32_t hxsw = (hx >> 1) & 3u;
            smem_pix[p] = ok
                ? ((hxsw << 24) | static_cast<uint32_t>((iy - y_in_base0) * W_DIM + ix))
                : (0x80000000u | (hxsw << 24));
        }
    }
    __syncthreads();

    const int ci0_blks = CI0 >> 5;
    const int ci_blks = (CI0 + (IS_JOINED ? CI1 : 0)) >> 5;

    const int b_row0 = tid >> 2, b_vec = tid & 3;
    const uint32_t b_smem_off0 = static_cast<uint32_t>((b_row0 * BK + (b_vec ^ ((b_row0 >> 1) & 3)) * 8) * sizeof(__half));
    const __half* W_ptr0 = w_in + static_cast<size_t>(static_cast<int>(blockIdx.x) * BN + b_row0) * BK + b_vec * 8;

    const uint32_t A_base = smem_u32(A_smem);
    const uint32_t B_base = A_base + static_cast<uint32_t>(A_STAGE_BYTES);

    auto load_B = [&](int st) {
        const uint32_t sb = B_base + static_cast<uint32_t>(st * B_STAGE_BYTES) + b_smem_off0;
        cp_async_ca_16_full(sb, W_ptr0);
        cp_async_ca_16_full(sb + 2048u, W_ptr0 + 1024);
        W_ptr0 += (CO << 5);
    };
    auto load_A_all = [&](int ci) {
        const bool use_x1 = IS_JOINED && (ci >= ci0_blks);
        const __half* x_src = use_x1 ? x1_in : x0_in;
        const int stride_c = use_x1 ? CI1 : CI0;
        const int32_t p_delta = use_x1 ? ((y_in_base0 - y_in_base1) * W_DIM) : 0;
        const int c_off = ((use_x1 ? (ci - ci0_blks) : ci) << 5) + (tid & 3) * 8;
        #pragma unroll 2
        for (int it = 0; it < A_ITERS; ++it) {
            const int idx = tid + it * BT;
            if (idx < A_CHUNKS) {
                const int p = idx >> 2;
                const uint32_t pk = smem_pix[p];
                const int valid = (static_cast<int32_t>(pk) >= 0);
                const int32_t pix0 = static_cast<int32_t>(pk & 0x00FFFFFFu);
                const uint32_t soff = static_cast<uint32_t>((p * BK + ((tid & 3) ^ static_cast<int>((pk >> 24) & 3u)) * 8) * sizeof(__half));
                const __half* src = valid ? (x_src + static_cast<size_t>(pix0 + p_delta) * stride_c + c_off) : x_src;
                cp_async_cg_16(A_base + soff, src, valid);
            }
        }
    };

    const int oy_base = wm * IM_TILES;
    uint32_t a_ldm_kx[3];
    #pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
        const int hx = (lane & 15) + kx;
        a_ldm_kx[kx] = static_cast<uint32_t>(((oy_base * W_HALO + hx) * BK + ((lane >> 4) ^ ((hx >> 1) & 3)) * 8) * sizeof(__half));
    }
    const int b_r0 = wn * 32 + ((lane >> 4) * 8) + (lane & 7);
    const uint32_t b_ldm = static_cast<uint32_t>((b_r0 * BK + (((lane >> 3) & 1) ^ ((b_r0 >> 1) & 3)) * 8) * sizeof(__half));

    load_A_all(0);
    load_B(0);
    cp_async_commit();
    load_B(1);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    float acc_f[IM_TILES][4][4];
    #pragma unroll
    for (int im = 0; im < IM_TILES; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc_f[im][in][0] = acc_f[im][in][1] = acc_f[im][in][2] = acc_f[im][in][3] = 0.0f;

    #pragma unroll 1
    for (int ci = 0; ci < ci_blks; ++ci) {
        const bool has_next = (ci + 1 < ci_blks);
        if constexpr (PRE_PRELU) {
            const __half2 slope_in2 = __float2half2_rn(slope_in);
            uint4* a_u4 = reinterpret_cast<uint4*>(A_smem);
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                const int idx = tid + it * BT;
                if (idx < A_CHUNKS) a_u4[idx] = prelu_u4_le1(a_u4[idx], slope_in2);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int b_rd_c = tap % 3;
            const int b_wr_c = (tap + 2) % 3;
            const int ky = tap / 3, kx = tap - ky * 3;
            if (tap < 7) {
                load_B(b_wr_c);
                cp_async_commit();
            } else if (tap == 7 && has_next) {
                load_B(0);
                cp_async_commit();
            }
            const uint32_t b_rd_base = B_base + static_cast<uint32_t>(b_rd_c * B_STAGE_BYTES);
            const uint32_t aks0 = A_base + a_ldm_kx[kx] + static_cast<uint32_t>(ky * ROW_BYTES);
            const uint32_t aks1 = A_base + (a_ldm_kx[kx] ^ 32u) + static_cast<uint32_t>(ky * ROW_BYTES);
            uint32_t af[2][4];
            ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], aks0);
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t xmask = ks ? 32u : 0u;
                const uint32_t aks = ks ? aks1 : aks0;
                uint32_t bf[4][2];
                ldmatrix_x4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], b_rd_base + (b_ldm ^ xmask));
                ldmatrix_x4(bf[2][0], bf[2][1], bf[3][0], bf[3][1], b_rd_base + (b_ldm ^ xmask) + 1024u);
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    const int c = im & 1, n = c ^ 1;
                    if (im + 1 < 4)
                        ldmatrix_x4(af[n][0], af[n][1], af[n][2], af[n][3], aks + static_cast<uint32_t>((im + 1) * ROW_BYTES));
                    else if (ks == 0)
                        ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], aks1);
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        mma_m16n8k16_f32(acc_f[im][in][0], acc_f[im][in][1], acc_f[im][in][2], acc_f[im][in][3],
                                         af[c][0], af[c][1], af[c][2], af[c][3], bf[in][0], bf[in][1]);
                    }
                }
            }
            if (tap < 7) {
                cp_async_wait<1>();
                __syncthreads();
            } else if (tap == 7) {
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncthreads();
            } else {
                __syncthreads();
            }
        }
        if (has_next) {
            load_A_all(ci + 1);
            cp_async_commit();
            load_B(1);
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();
        }
    }

    const int co_base = static_cast<int>(blockIdx.x) * BN;
    const int ox_tile = static_cast<int>(blockIdx.y >> sw_shift) * TW;
    const int oy_tile = y_out_lo + static_cast<int>((blockIdx.z << sw_shift) | (blockIdx.y & ((1u << sw_shift) - 1u))) * TH;
    __half* smem_out = reinterpret_cast<__half*>(smem_raw);
    const int grp = lane >> 2, col_in = (lane & 3) * 2;
    if constexpr (ADD_SKIP) {
        const uint32_t out_saddr = smem_u32(smem_out);
        #pragma unroll 1
        for (int idx = tid; idx < BM * 8; idx += BT) {
            const int m = idx >> 3, c8 = idx & 7;
            const int oy = oy_tile + (m >> 4), ox = ox_tile + (m & 15);
            const int ok = (oy < y_out_hi && ox < W_DIM);
            const __half* sptr = ok
                ? (skip_in + (static_cast<size_t>(oy - y_skip_base) * W_DIM + ox) * CO + co_base + (c8 << 3))
                : skip_in;
            cp_async_cg_16(out_saddr + static_cast<uint32_t>((m * OUT_STRIDE + (c8 << 3)) * 2), sptr, ok);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = wn * 32 + in * 8 + col_in;
        const float b0 = __ldg(bias + co_base + c0);
        const float b1 = __ldg(bias + co_base + c0 + 1);
        #pragma unroll
        for (int im = 0; im < IM_TILES; ++im) {
            const int r0 = (oy_base + im) * 16 + grp, r1 = r0 + 8;
            float v0 = acc_f[im][in][0] + b0, v1 = acc_f[im][in][1] + b1;
            float v2 = acc_f[im][in][2] + b0, v3 = acc_f[im][in][3] + b1;
            if constexpr (ADD_SKIP) {
                float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(smem_out + r0 * OUT_STRIDE + c0));
                float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(smem_out + r1 * OUT_STRIDE + c0));
                v0 += s0.x; v1 += s0.y; v2 += s1.x; v3 += s1.y;
            }
            if constexpr (POST_PRELU) {
                v0 = prelu_f32_le1(v0, slope_out); v1 = prelu_f32_le1(v1, slope_out);
                v2 = prelu_f32_le1(v2, slope_out); v3 = prelu_f32_le1(v3, slope_out);
            }
            *reinterpret_cast<__half2*>(smem_out + r0 * OUT_STRIDE + c0) = __floats2half2_rn(v0, v1);
            *reinterpret_cast<__half2*>(smem_out + r1 * OUT_STRIDE + c0) = __floats2half2_rn(v2, v3);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < BM * 8; idx += BT) {
        const int m = idx >> 3, c8 = idx & 7;
        const int oy = oy_tile + (m >> 4), ox = ox_tile + (m & 15);
        if (oy < y_out_hi && ox < W_DIM) {
            *reinterpret_cast<uint4*>(out_band + (static_cast<size_t>(oy - y_out_base) * W_DIM + ox) * CO + co_base + (c8 << 3)) =
                *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + (c8 << 3));
        }
    }
}

// ============================================================================
// Kernel 3: 4-CTA/SM (16w/SM!) 17x33 Even/Odd 2D-Halo BK=16 Stride-2 Conv (down10/11/20/21)
//   - TH=8, TW=16 (BM=128), BN=64, BK=16, 128T, 24,192 B SMEM -> 4 CTAs/SM, 114 regs, 0B spill!
// ============================================================================
__global__ void __launch_bounds__(128, 4)
conv3x3_s2_bk16_halo_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ w_bk16,
    const float* __restrict__ bias,
    __half* __restrict__ out,
    int W_in, int W_out, int CI, int CO,
    int y_out_lo, int y_out_hi, int y_out_base,
    int y_in_base, int y_in_valid_lo, int y_in_valid_hi,
    float slope_in, float slope_out, int sw_shift
) {
    constexpr int TH = 8, TW = 16, BM = 128, BN = 64, BK = 16;
    constexpr int HALO_H = 17, HALO_PX = 561, EVEN_W = 17, ODD_W = 16;
    constexpr int A_EVEN_BYTES = HALO_H * EVEN_W * BK * 2;       // 9,248 B
    constexpr int A_TOTAL = ((HALO_PX * BK * 2 + 127) & ~127);   // 18,048 B
    constexpr int B_STAGE = BN * BK * 2;                         // 2,048 B
    constexpr int A_CHUNKS = HALO_PX * 2;                        // 1,122 uint4s -> 9 iters/thread
    constexpr int BT = 128, OUT_STRIDE = BN + 8;

    extern __shared__ __align__(128) char smem[];
    const uint32_t A_base = smem_u32(smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp >> 1, wn = warp & 1;
    if (y_out_lo + static_cast<int>((blockIdx.z << sw_shift) | (blockIdx.y & ((1u << sw_shift) - 1u))) * TH >= y_out_hi) return;
    const int n_ci = CI >> 4;

    const __half* Wptr = w_bk16 + static_cast<size_t>(static_cast<int>(blockIdx.x) * BN + (tid >> 1)) * BK + (tid & 1) * 8;

    auto ld_B = [&](int st) {
        const int b_r = tid >> 1, b_ck = tid & 1;
        const uint32_t b_soff = static_cast<uint32_t>((b_r * 2 + (b_ck ^ ((b_r >> 2) & 1))) * 16);
        cp_async_ca_16_full(A_base + static_cast<uint32_t>(A_TOTAL + st * B_STAGE) + b_soff, Wptr);
        Wptr += (CO << 4);
    };
    auto ld_A = [&](int ci) {
        const int ck = tid & 1;
        const int c_off = (ci << 4) + (ck << 3);
        const int ox_tile = static_cast<int>(blockIdx.y >> sw_shift) * TW;
        const int oy_tile = y_out_lo + static_cast<int>((blockIdx.z << sw_shift) | (blockIdx.y & ((1u << sw_shift) - 1u))) * TH;
        #pragma unroll 1
        for (int it = 0; it < 9; ++it) {
            const uint32_t idx = static_cast<uint32_t>(tid + it * BT);
            if (idx < static_cast<uint32_t>(A_CHUNKS)) {
                const uint32_t p = idx >> 1, hy = (p * 1986u) >> 16, hx = p - hy * 33u;
                const int iy = 2 * oy_tile - 1 + static_cast<int>(hy), ix = 2 * ox_tile - 1 + static_cast<int>(hx);
                const int v = (iy >= y_in_valid_lo && iy < y_in_valid_hi && ix >= 0 && ix < W_in);
                const uint32_t col = hx >> 1;
                const uint32_t sw_ck = static_cast<uint32_t>(ck) ^ ((col >> 2) & 1u);
                const uint32_t soff = ((hx & 1u) == 0u)
                    ? (((hy * EVEN_W + col) * 2u + sw_ck) * 16u)
                    : (static_cast<uint32_t>(A_EVEN_BYTES) + ((hy * ODD_W + col) * 2u + sw_ck) * 16u);
                const __half* src = v ? (x_in + (static_cast<size_t>(iy - y_in_base) * W_in + ix) * CI + c_off) : x_in;
                cp_async_cg_16(A_base + soff, src, v);
            }
        }
    };

    const int oxl = lane & 15, ack = lane >> 4;
    constexpr uint32_t ERB = EVEN_W * BK * 2, ORB = ODD_W * BK * 2;
    const int br = wn * 32 + ((lane >> 4) * 8) + (lane & 7);
    const uint32_t b_ldm = static_cast<uint32_t>((br * 2 + (((lane >> 3) & 1) ^ ((br >> 2) & 1))) * 16);

    ld_A(0);
    ld_B(0);
    cp_async_commit();
    ld_B(1);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    int b_rd = 0, b_wr = 2, rem_b = n_ci * 9 - 2;
    #pragma unroll 1
    for (int ci = 0; ci < n_ci; ++ci) {
        const __half2 sl2 = __float2half2_rn(slope_in);
        uint4* au4 = reinterpret_cast<uint4*>(smem);
        #pragma unroll
        for (int it = 0; it < 9; ++it) {
            const int idx = tid + it * BT;
            if (idx < A_CHUNKS) au4[idx] = prelu_u4_le1(au4[idx], sl2);
        }
        __syncthreads();
        #pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int ky = tap / 3, kx = tap - ky * 3;
            if (rem_b > 0) {
                ld_B(b_wr);
                if (++b_wr == 3) b_wr = 0;
                --rem_b;
                cp_async_commit();
            }
            const uint32_t b_rd_base = A_base + static_cast<uint32_t>(A_TOTAL + b_rd * B_STAGE);
            const int col_a = oxl + (kx == 2 ? 1 : 0);
            const uint32_t a_col_off = static_cast<uint32_t>((col_a * 2 + (ack ^ ((col_a >> 2) & 1))) * 16);
            const uint32_t a_tap = A_base + ((kx == 1)
                ? (static_cast<uint32_t>(A_EVEN_BYTES) + a_col_off + static_cast<uint32_t>((wm * 8 + ky) * ORB))
                : (a_col_off + static_cast<uint32_t>((wm * 8 + ky) * ERB)));
            const uint32_t a_st = (kx == 1) ? (2u * ORB) : (2u * ERB);

            uint32_t bf[4][2];
            ldmatrix_x4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], b_rd_base + b_ldm);
            ldmatrix_x4(bf[2][0], bf[2][1], bf[3][0], bf[3][1], b_rd_base + b_ldm + 512u);
            uint32_t af[2][4];
            ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], a_tap);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                const int c = im & 1, n = c ^ 1;
                if (im + 1 < 4) ldmatrix_x4(af[n][0], af[n][1], af[n][2], af[n][3], a_tap + static_cast<uint32_t>((im + 1) * a_st));
                #pragma unroll
                for (int in = 0; in < 4; ++in)
                    mma_m16n8k16_f32(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], af[c][0], af[c][1], af[c][2], af[c][3], bf[in][0], bf[in][1]);
            }

            if (++b_rd == 3) b_rd = 0;
            if (tap < 8) {
                if (rem_b > 0) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncthreads();
            } else {
                if (ci + 1 == n_ci) cp_async_wait<0>();
                __syncthreads();
            }
        }
        if (ci + 1 < n_ci) {
            ld_A(ci + 1);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const int ox_tile = static_cast<int>(blockIdx.y >> sw_shift) * TW;
    const int oy_tile = y_out_lo + static_cast<int>((blockIdx.z << sw_shift) | (blockIdx.y & ((1u << sw_shift) - 1u))) * TH;
    __half* so = reinterpret_cast<__half*>(smem);
    const int g = lane >> 2, c_in = (lane & 3) * 2;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = wn * 32 + in * 8 + c_in;
        const float b0 = __ldg(bias + n_base + c0), b1 = __ldg(bias + n_base + c0 + 1);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            const int r0 = (wm * 4 + im) * 16 + g;
            *reinterpret_cast<__half2*>(so + r0 * OUT_STRIDE + c0) =
                __floats2half2_rn(prelu_f32_le1(acc[im][in][0] + b0, slope_out), prelu_f32_le1(acc[im][in][1] + b1, slope_out));
            *reinterpret_cast<__half2*>(so + (r0 + 8) * OUT_STRIDE + c0) =
                __floats2half2_rn(prelu_f32_le1(acc[im][in][2] + b0, slope_out), prelu_f32_le1(acc[im][in][3] + b1, slope_out));
        }
    }
    __syncthreads();
    #pragma unroll
    for (int idx = tid; idx < BM * 8; idx += BT) {
        const int m = idx >> 3, c8 = idx & 7;
        const int oy = oy_tile + (m >> 4), ox = ox_tile + (m & 15);
        if (oy < y_out_hi && ox < W_out) {
            *reinterpret_cast<uint4*>(out + (static_cast<size_t>(oy - y_out_base) * W_out + ox) * CO + n_base + (c8 << 3)) =
                *reinterpret_cast<const uint4*>(so + m * OUT_STRIDE + (c8 << 3));
        }
    }
}

// ============================================================================
// Kernel 4B: 4-CTA/SM (16w/SM!) BN=64 TH=8 TW=16 Q-Aligned Deconv (4x4, s=2, p=1)
//   - 22,144 B SMEM <= 24 KB, <=128 regs, 0B spill, pipelined cross-cc B prefetch!
// ============================================================================
template <int C_IN, int C_OUT, bool CA_B>
__global__ void __launch_bounds__(128, 4)
deconv4x4_4cta_kernel(
    const __half* __restrict__ up_in,
    const __half* __restrict__ w_packed,
    const float* __restrict__ bias,
    __half* __restrict__ u_buf,
    int H_in, int W_in, int W_out,
    int iy_start, int iy_end, int u_y0, int u_y1,
    float alpha_in, float alpha_up
) {
    constexpr int TH = 8, TW = 16, HALO_W = 17, HALO_PX = 153;
    constexpr int BM = 128, BN = 64, BK = 32, NUM_THREADS = 128;
    constexpr int N_TOTAL = 4 * C_OUT, C_CHUNKS = C_IN / BK;
    constexpr int A_BUF_BYTES = ((HALO_PX * BK * 2 + 127) & ~127); // 9,856 B
    constexpr int B_STAGE_BYTES = BN * BK * 2;                     // 4,096 B
    constexpr int ROWS_PER_LD = 32, A_ITERS = 5, B_ITERS = 2;
    constexpr uint32_t SMEM_B_STRIDE = ROWS_PER_LD * BK * 2;

    extern __shared__ __align__(128) char smem_raw[];
    const uint32_t smem_base = smem_u32(smem_raw);
    const uint32_t smem_b_base = smem_base + A_BUF_BYTES;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int wm = warp_id >> 1, wn = warp_id & 1;

    const int q = static_cast<int>(blockIdx.x) & 3;
    const int co_base = (static_cast<int>(blockIdx.x) >> 2) * BN;
    const int qy = q >> 1, qx = q & 1, q_w = 3 - q;
    const int y_off = qy - 1, x_off = qx - 1;
    const int ix_base = static_cast<int>(blockIdx.y) * TW;
    const int iy_base = iy_start + static_cast<int>(blockIdx.z) * TH;

    const int ld_row0 = tid >> 2, ld_col = tid & 3;
    const uint32_t smem_b_off0 = swizzle_off<BK>(ld_row0, ld_col);
    const __half* b_col_base = w_packed + static_cast<size_t>(q_w * C_OUT + co_base + ld_row0) * C_IN + ld_col * 8;

    const int b_ld_mat = lane >> 3;
    const int b_ld_r_off = (b_ld_mat >> 1) * 8 + (lane & 7), b_ld_c_off = (b_ld_mat & 1);
    const uint32_t b_ld_off0 = swizzle_off<BK>(wn * 32 + b_ld_r_off, b_ld_c_off);
    const uint32_t b_ld_off1 = swizzle_off<BK>(wn * 32 + 16 + b_ld_r_off, b_ld_c_off);

    const int a_ld_mat = lane >> 3;
    const int a_ld_r_off = (a_ld_mat & 1) * 8 + (lane & 7), a_ld_c_off = (a_ld_mat >> 1);

    auto load_a_chunk = [&](int cc) {
        const int c_off = cc * BK + ld_col * 8;
        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            const int p = ld_row0 + i * ROWS_PER_LD;
            if (p < HALO_PX) {
                const int hy = (p * 3856) >> 16;
                const int hx = p - hy * HALO_W;
                const int iy = iy_base + y_off + hy, ix = ix_base + x_off + hx;
                const int v = (static_cast<unsigned>(iy) < static_cast<unsigned>(H_in)) &&
                              (static_cast<unsigned>(ix) < static_cast<unsigned>(W_in));
                const __half* gptr = v ? (up_in + (static_cast<size_t>(iy) * W_in + ix) * C_IN + c_off) : up_in;
                cp_async_cg_16(smem_base + swizzle_off<BK>(p, ld_col), gptr, v);
            }
        }
    };
    auto load_b_tap = [&](uint32_t b_stage_addr, int cc, int p) {
        const __half* b_step = b_col_base + static_cast<size_t>(p) * (N_TOTAL * C_IN) + cc * BK;
        #pragma unroll
        for (int i = 0; i < B_ITERS; ++i) {
            if constexpr (CA_B)
                cp_async_ca_16_full(b_stage_addr + smem_b_off0 + i * SMEM_B_STRIDE,
                                    b_step + static_cast<size_t>(i * ROWS_PER_LD) * C_IN);
            else
                cp_async_cg_16_full(b_stage_addr + smem_b_off0 + i * SMEM_B_STRIDE,
                                    b_step + static_cast<size_t>(i * ROWS_PER_LD) * C_IN);
        }
    };

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const __half2 alpha_in2 = __float2half2_rn(alpha_in);

    auto mma_tap = [&](uint32_t b_base, int dy, int dx) {
        const int p0 = (wm * 4 + dy) * HALO_W + a_ld_r_off + dx;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const uint32_t xmask = static_cast<uint32_t>(kk * 0x20);
            uint32_t bf[4][2];
            ldmatrix_x4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], b_base + (b_ld_off0 ^ xmask));
            ldmatrix_x4(bf[2][0], bf[2][1], bf[3][0], bf[3][1], b_base + (b_ld_off1 ^ xmask));
            uint32_t af[2][4];
            ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], (smem_base + swizzle_off<BK>(p0, a_ld_c_off)) ^ xmask);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int c = mi & 1, n = c ^ 1;
                if (mi + 1 < 4) {
                    ldmatrix_x4(af[n][0], af[n][1], af[n][2], af[n][3],
                                (smem_base + swizzle_off<BK>(p0 + (mi + 1) * HALO_W, a_ld_c_off)) ^ xmask);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k16_f32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     af[c][0], af[c][1], af[c][2], af[c][3], bf[ni][0], bf[ni][1]);
                }
            }
        }
    };

    constexpr int A_U4_CNT = (HALO_PX * BK) >> 3;
    #pragma unroll 1
    for (int cc = 0; cc < C_CHUNKS; ++cc) {
        load_a_chunk(cc);
        load_b_tap(smem_b_base, cc, 0);
        cp_async_commit();
        load_b_tap(smem_b_base + B_STAGE_BYTES, cc, 1);
        cp_async_commit();

        cp_async_wait<1>();
        __syncthreads();
        uint4* a_u4 = reinterpret_cast<uint4*>(smem_raw);
        #pragma unroll
        for (int idx = tid; idx < A_U4_CNT; idx += NUM_THREADS) {
            a_u4[idx] = prelu_u4_le1(a_u4[idx], alpha_in2);
        }
        __syncthreads();

        load_b_tap(smem_b_base + 2 * B_STAGE_BYTES, cc, 2);
        cp_async_commit();
        mma_tap(smem_b_base, 0, 0);

        cp_async_wait<1>();
        __syncthreads();
        load_b_tap(smem_b_base, cc, 3);
        cp_async_commit();
        mma_tap(smem_b_base + B_STAGE_BYTES, 0, 1);

        cp_async_wait<1>();
        __syncthreads();
        mma_tap(smem_b_base + 2 * B_STAGE_BYTES, 1, 0);

        cp_async_wait<0>();
        __syncthreads();
        mma_tap(smem_b_base, 1, 1);
        if (cc + 1 < C_CHUNKS) __syncthreads();
    }

    __syncthreads();
    constexpr int EP_STRIDE = BN + 8;
    __half* smem_ep = reinterpret_cast<__half*>(smem_raw);
    const int g = lane >> 2, t = lane & 3;
    const int base_m = wm * 64, base_n = wn * 32;

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int col = base_n + ni * 8 + t * 2;
        const float b0 = __ldg(bias + co_base + col), b1 = __ldg(bias + co_base + col + 1);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = base_m + mi * 16 + g, r1 = r0 + 8;
            *reinterpret_cast<__half2*>(&smem_ep[r0 * EP_STRIDE + col]) =
                __floats2half2_rn(prelu_f32_le1(acc[mi][ni][0] + b0, alpha_up), prelu_f32_le1(acc[mi][ni][1] + b1, alpha_up));
            *reinterpret_cast<__half2*>(&smem_ep[r1 * EP_STRIDE + col]) =
                __floats2half2_rn(prelu_f32_le1(acc[mi][ni][2] + b0, alpha_up), prelu_f32_le1(acc[mi][ni][3] + b1, alpha_up));
        }
    }
    __syncthreads();

    const int ep_row0 = tid >> 3, co = (tid & 7) << 3;
    #pragma unroll
    for (int rr = ep_row0; rr < BM; rr += 16) {
        const int iy = iy_base + (rr >> 4), ix = ix_base + (rr & 15);
        if (iy < iy_end && ix < W_in) {
            const int oy = (iy << 1) + qy;
            if (oy >= u_y0 && oy < u_y1) {
                const int ox = (ix << 1) + qx;
                *reinterpret_cast<int4*>(&u_buf[(static_cast<size_t>(oy - u_y0) * W_out + ox) * C_OUT + co_base + co]) =
                    *reinterpret_cast<const int4*>(&smem_ep[rr * EP_STRIDE + co]);
            }
        }
    }
}

// ============================================================================
// Kernel 6: SM89 4-Sub-Lattice Double-Buffered-A + 3-Stage-B BK=32 Stride-2 Conv (3-CTA/SM)
//   - Compile-time <SUB> unrolled A loads + unrolled SMEM PReLU + 3-stage B lookahead!
//   - 31,360 B SMEM (3 CTAs/SM = 94.1 KB <= 99 KB), <= 168 regs, 0B spill!
// ============================================================================
constexpr int SMEM_S2_POLY_3CTA = 31360; // A0(9856) + A1(9216) + 3*B(12288) = 31,360 B

template <int SUB>
__device__ __forceinline__ void load_s2_poly_sub(
    uint32_t dst_base, const __half* __restrict__ x_in,
    int W_in, int CI, int ox_tile, int oy_tile,
    int y_in_base, int y_in_valid_lo, int y_in_valid_hi, int ci, int tid
) {
    constexpr int BK = 32, BT = 128;
    constexpr int y0_off = (SUB < 2) ? -1 : 0;
    constexpr int x0_off = (SUB & 1) ? 0 : -1;
    constexpr int chunks = (SUB == 0) ? 612 : ((SUB == 1) ? 576 : ((SUB == 2) ? 544 : 512));
    constexpr int iters  = (chunks + BT - 1) / BT;
    constexpr bool is16  = (SUB & 1) != 0;
    const int c_off = (ci << 5) + ((tid & 3) << 3);
    #pragma unroll
    for (int it = 0; it < iters; ++it) {
        const int idx = tid + it * BT;
        if (idx < chunks) {
            const uint32_t p = static_cast<uint32_t>(idx >> 2);
            uint32_t ry, rx;
            if constexpr (is16) {
                ry = p >> 4;
                rx = p & 15u;
            } else {
                ry = (p * 3856u) >> 16;
                rx = p - ry * 17u;
            }
            const int iy = (oy_tile << 1) + y0_off + static_cast<int>(ry << 1);
            const int ix = (ox_tile << 1) + x0_off + static_cast<int>(rx << 1);
            const int v = (iy >= y_in_valid_lo && iy < y_in_valid_hi && static_cast<unsigned>(ix) < static_cast<unsigned>(W_in));
            const uint32_t soff = static_cast<uint32_t>((p * BK + ((tid & 3) ^ static_cast<int>((rx >> 1) & 3u)) * 8) * 2);
            const __half* src = v ? (x_in + (static_cast<size_t>(iy - y_in_base) * W_in + ix) * CI + c_off) : x_in;
            cp_async_cg_16(dst_base + soff, src, v);
        }
    }
}

__global__ void __launch_bounds__(128, 3)
conv3x3_s2_bk32_poly_3cta_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ w_poly,
    const float* __restrict__ bias,
    __half* __restrict__ out,
    int W_in, int W_out, int CI, int CO,
    int y_out_lo, int y_out_hi, int y_out_base,
    int y_in_base, int y_in_valid_lo, int y_in_valid_hi,
    float slope_in, float slope_out, int sw_shift
) {
    constexpr int TH = 8, TW = 16, BM = 128, BN = 64, BK = 32, BT = 128;
    constexpr uint32_t A0_OFF = 0u, A1_OFF = 9856u, B_OFF = 19072u;
    constexpr uint32_t B_STAGE_BYTES = 4096u;
    constexpr int OUT_STRIDE = BN + 8;

    extern __shared__ __align__(128) char smem_raw[];
    const uint32_t A0_base = smem_u32(smem_raw);
    const uint32_t A1_base = A0_base + A1_OFF;
    const uint32_t B_base  = A0_base + B_OFF;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int ox_tile = static_cast<int>(blockIdx.y >> sw_shift) * TW;
    const int oy_tile = y_out_lo + static_cast<int>((blockIdx.z << sw_shift) | (blockIdx.y & ((1u << sw_shift) - 1u))) * TH;
    if (oy_tile >= y_out_hi) return;

    const int ci_blks = CI >> 5;
    const int b_row0 = tid >> 2, b_vec = tid & 3;
    const uint32_t b_smem_off0 = static_cast<uint32_t>((b_row0 * BK + (b_vec ^ ((b_row0 >> 1) & 3)) * 8) * 2);
    const __half* W_ptr0 = w_poly + static_cast<size_t>(static_cast<int>(blockIdx.x) * BN + b_row0) * BK + b_vec * 8;
    const int32_t w_stride = CO << 5;

    auto load_B = [&](int st) {
        const uint32_t sb = B_base + static_cast<uint32_t>(st) * B_STAGE_BYTES + b_smem_off0;
        cp_async_ca_16_full(sb, W_ptr0);
        cp_async_ca_16_full(sb + 2048u, W_ptr0 + 1024);
        W_ptr0 += w_stride;
    };

    const __half2 sl2 = __float2half2_rn(slope_in);
    auto prelu_A = [&](uint32_t off_bytes, int chunks) {
        uint4* au4 = reinterpret_cast<uint4*>(smem_raw + off_bytes);
        #pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int idx = tid + it * BT;
            if (idx < chunks) au4[idx] = prelu_u4_le1(au4[idx], sl2);
        }
        __syncthreads();
    };

    const int b_r0 = wn * 32 + ((lane >> 4) * 8) + (lane & 7);
    const uint32_t b_ldm = static_cast<uint32_t>((b_r0 * BK + (((lane >> 3) & 1) ^ ((b_r0 >> 1) & 3)) * 8) * 2);

    float acc[4][4][4];
    #pragma unroll
    for (int im = 0; im < 4; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    auto mma_tap = [&](uint32_t a_buf, int b_st, int sw_dim, int ky_s, int kx_s) {
        const uint32_t b_rd_base = B_base + static_cast<uint32_t>(b_st) * B_STAGE_BYTES;
        const int rx_l = (lane & 15) + kx_s;
        const int ry_l0 = wm * 4 + ky_s;
        const uint32_t row_b = static_cast<uint32_t>(sw_dim * BK * 2);
        const uint32_t aks0 = a_buf + static_cast<uint32_t>(((ry_l0 * sw_dim + rx_l) * BK + ((lane >> 4) ^ ((rx_l >> 1) & 3)) * 8) * 2);
        const uint32_t aks1 = aks0 ^ 32u;
        uint32_t af[2][4];
        ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], aks0);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t xmask = ks ? 32u : 0u;
            const uint32_t aks = ks ? aks1 : aks0;
            uint32_t bf[4][2];
            ldmatrix_x4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], b_rd_base + (b_ldm ^ xmask));
            ldmatrix_x4(bf[2][0], bf[2][1], bf[3][0], bf[3][1], b_rd_base + (b_ldm ^ xmask) + 1024u);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                const int c = im & 1, n = c ^ 1;
                if (im + 1 < 4)
                    ldmatrix_x4(af[n][0], af[n][1], af[n][2], af[n][3], aks + static_cast<uint32_t>(im + 1) * row_b);
                else if (ks == 0)
                    ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], aks1);
                #pragma unroll
                for (int in = 0; in < 4; ++in)
                    mma_m16n8k16_f32(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                                     af[c][0], af[c][1], af[c][2], af[c][3], bf[in][0], bf[in][1]);
            }
        }
    };

    // Prologue: Sub 0 + B(0) + B(1)
    load_s2_poly_sub<0>(A0_base, x_in, W_in, CI, ox_tile, oy_tile, y_in_base, y_in_valid_lo, y_in_valid_hi, 0, tid);
    load_B(0);
    cp_async_commit();
    load_B(1);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    #pragma unroll 1
    for (int ci = 0; ci < ci_blks; ++ci) {
        const bool has_next = (ci + 1 < ci_blks);
        // ---- Sub 0 (A0, 9x17, 4 taps: 0,2,6,8 -> B stages 0,1,2,0) ----
        prelu_A(A0_OFF, 612);
        load_B(2); cp_async_commit();
        mma_tap(A0_base, 0, 17, 0, 0);
        cp_async_wait<1>(); __syncthreads();

        load_B(0); cp_async_commit();
        mma_tap(A0_base, 1, 17, 0, 1);
        cp_async_wait<1>(); __syncthreads();

        load_B(1);
        load_s2_poly_sub<1>(A1_base, x_in, W_in, CI, ox_tile, oy_tile, y_in_base, y_in_valid_lo, y_in_valid_hi, ci, tid);
        cp_async_commit();
        mma_tap(A0_base, 2, 17, 1, 0);
        cp_async_wait<1>(); __syncthreads();

        load_B(2); cp_async_commit();
        mma_tap(A0_base, 0, 17, 1, 1);
        cp_async_wait<1>(); __syncthreads();

        // ---- Sub 1 (A1, 9x16, 2 taps: 1,7 -> B stages 1,2) ----
        prelu_A(A1_OFF, 576);
        load_B(0);
        load_s2_poly_sub<2>(A0_base, x_in, W_in, CI, ox_tile, oy_tile, y_in_base, y_in_valid_lo, y_in_valid_hi, ci, tid);
        cp_async_commit();
        mma_tap(A1_base, 1, 16, 0, 0);
        cp_async_wait<1>(); __syncthreads();

        load_B(1); cp_async_commit();
        mma_tap(A1_base, 2, 16, 1, 0);
        cp_async_wait<1>(); __syncthreads();

        // ---- Sub 2 (A0, 8x17, 2 taps: 3,5 -> B stages 0,1) ----
        prelu_A(A0_OFF, 544);
        load_B(2);
        load_s2_poly_sub<3>(A1_base, x_in, W_in, CI, ox_tile, oy_tile, y_in_base, y_in_valid_lo, y_in_valid_hi, ci, tid);
        cp_async_commit();
        mma_tap(A0_base, 0, 17, 0, 0);
        cp_async_wait<1>(); __syncthreads();

        if (has_next) { load_B(0); cp_async_commit(); }
        mma_tap(A0_base, 1, 17, 0, 1);
        if (has_next) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        // ---- Sub 3 (A1, 8x16, 1 tap: 4 -> B stage 2) ----
        prelu_A(A1_OFF, 512);
        if (has_next) {
            load_s2_poly_sub<0>(A0_base, x_in, W_in, CI, ox_tile, oy_tile, y_in_base, y_in_valid_lo, y_in_valid_hi, ci + 1, tid);
            cp_async_commit();
            load_B(1);
            cp_async_commit();
        }
        mma_tap(A1_base, 2, 16, 0, 0);
        if (has_next) cp_async_wait<1>();
        __syncthreads();
    }

    const int n_base = static_cast<int>(blockIdx.x) * BN;
    __half* so = reinterpret_cast<__half*>(smem_raw);
    const int g = lane >> 2, c_in = (lane & 3) * 2;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = wn * 32 + in * 8 + c_in;
        const float b0 = __ldg(bias + n_base + c0), b1 = __ldg(bias + n_base + c0 + 1);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            const int r0 = (wm * 4 + im) * 16 + g;
            *reinterpret_cast<__half2*>(so + r0 * OUT_STRIDE + c0) =
                __floats2half2_rn(prelu_f32_le1(acc[im][in][0] + b0, slope_out), prelu_f32_le1(acc[im][in][1] + b1, slope_out));
            *reinterpret_cast<__half2*>(so + (r0 + 8) * OUT_STRIDE + c0) =
                __floats2half2_rn(prelu_f32_le1(acc[im][in][2] + b0, slope_out), prelu_f32_le1(acc[im][in][3] + b1, slope_out));
        }
    }
    __syncthreads();
    #pragma unroll
    for (int idx = tid; idx < BM * 8; idx += BT) {
        const int m = idx >> 3, c8 = idx & 7;
        const int oy = oy_tile + (m >> 4), ox = ox_tile + (m & 15);
        if (oy < y_out_hi && ox < W_out) {
            *reinterpret_cast<uint4*>(out + (static_cast<size_t>(oy - y_out_base) * W_out + ox) * CO + n_base + (c8 << 3)) =
                *reinterpret_cast<const uint4*>(so + m * OUT_STRIDE + (c8 << 3));
        }
    }
}

// ============================================================================
// C Structs for Zero-Overhead C ABI (passed by pointer from phaseC_gridnet.py)
// ============================================================================
struct GridNetWeights {
    // Packed Direct weights [CI/64, 9, CO, 64] (head1_c16 is [9, 64, 16])
    const __half* w_head_1;     const float* b_head_1;
    const __half* w_head1_1;    const float* b_head1_1;
    const __half* w_j_x00_dir;  const __half* u_j_x00_wino;  const float* b_j_x00;

    const __half* w_res01_1;    const float* b_res01_1;
    const __half* w_res01_3;    const float* b_res01_3;
    const __half* w_d10_1;      const float* b_d10_1;
    const __half* w_d11_1;      const float* b_d11_1;

    const __half* w_head2_1;    const float* b_head2_1;
    const __half* w_j_x10_dir;  const __half* u_j_x10_wino;  const float* b_j_x10;
    const __half* w_res11_1;    const float* b_res11_1;
    const __half* w_j_x11_dir;  const __half* u_j_x11_wino;  const float* b_j_x11;
    const __half* w_d20_1;      const float* b_d20_1;
    const __half* w_d21_1;      const float* b_d21_1;

    const __half* w_head3_1;    const float* b_head3_1;
    const __half* w_j_x20_dir;  const float* b_j_x20;
    const __half* w_res21_1;    const float* b_res21_1;
    const __half* w_j_x21_dir;  const float* b_j_x21;
    const __half* w_res24_1;    const float* b_res24_1;
    const __half* w_res24_3;    const float* b_res24_3;
    const __half* w_res25_1;    const float* b_res25_1;
    const __half* w_res25_3;    const float* b_res25_3;

    const __half* w_up14_1;     const float* b_up14_1;
    const __half* w_res14_1;    const float* b_res14_1;
    const __half* w_j_x14_dir;  const __half* u_j_x14_wino;  const float* b_j_x14;
    const __half* w_up15_1;     const float* b_up15_1;
    const __half* w_res15_1;    const float* b_res15_1;
    const __half* w_j_x15_dir;  const __half* u_j_x15_wino;  const float* b_j_x15;

    const __half* w_up04_1;     const float* b_up04_1;
    const __half* w_res04_1;    const float* b_res04_1;
    const __half* w_j_x04_dir;  const __half* u_j_x04_wino;  const float* b_j_x04;
    const __half* w_up05_1;     const float* b_up05_1;
    const __half* w_res05_1;    const float* b_res05_1;
    const __half* w_j_x05_dir;  const __half* u_j_x05_wino;  const float* b_j_x05;

    const __half* w_tail_pre;   const float* b_tail_pre;

    // Polyphase BK=32 stride-2 packed weights for down10/11/20/21
    const __half* w_d10_poly;
    const __half* w_d11_poly;
    const __half* w_d20_poly;
    const __half* w_d21_poly;

    // All 43 PReLU slopes (all <= 1.0)
    float s_head_0, s_head_2;
    float s_head1_0, s_head1_2;
    float s_res01_0, s_res01_2;
    float s_d10_0, s_d10_2;
    float s_d11_0, s_d11_2;
    float s_head2_0, s_head2_2;
    float s_res11_0, s_res11_2;
    float s_d20_0, s_d20_2;
    float s_d21_0, s_d21_2;
    float s_head3_0, s_head3_2;
    float s_res21_0, s_res21_2;
    float s_res24_0, s_res24_2;
    float s_res25_0, s_res25_2;
    float s_up14_0, s_up14_2;
    float s_res14_0, s_res14_2;
    float s_up15_0, s_up15_2;
    float s_res15_0, s_res15_2;
    float s_up04_0, s_up04_2;
    float s_res04_0, s_res04_2;
    float s_up05_0, s_up05_2;
    float s_res05_0, s_res05_2;
    float s_tail_pre;
};

// Legacy 120-byte ABI (preserved 100% verbatim for backward-compatible 1080p callers!)
struct GridNetWorkspace {
    __half* x01_full;     // [544, 960, 64]
    __half* hd10_or_x14;  // [272, 480, 128] (h_d10 in S1/S2A, X14 in S2C/S3)
    __half* hd11_or_x15;  // [272, 480, 128] (h_d11 in S1/S2A, X15 in S2C/S3)
    __half* x11_full;     // [272, 480, 128]
    __half* r2_buf0;      // [136, 240, 192] (h_d20 -> X24)
    __half* r2_buf1;      // [136, 240, 192] (h_d21 -> X25)
    __half* r2_buf2;      // [136, 240, 192] (scratch ping)
    __half* r2_buf3;      // [136, 240, 192] (scratch pong)
    __half* band_b;       // L2 band scratch
    __half* band_c;       // L2 band scratch
    __half* band_d;       // L2 band scratch
    __half* band_e;       // L2 band scratch (aliases x11_full in S3!)
    void*   aux_stream;   // Optional secondary cudaStream_t for wave-tail DAG overlap
    void*   ev_fork;      // Pre-created cudaEvent_t for fork
    void*   ev_join;      // Pre-created cudaEvent_t for join
};
static_assert(sizeof(GridNetWorkspace) == 120, "Legacy GridNetWorkspace ABI must remain 120 bytes");

constexpr uint32_t GRIDNET_L2_ABI_VERSION = 2u;

// Versioned 136-byte dynamic-resolution ABI (used exclusively by *_v2 exports!)
struct GridNetWorkspaceV2 {
    uint32_t struct_bytes;  // must equal sizeof(GridNetWorkspaceV2) == 136
    uint32_t abi_version;   // must equal GRIDNET_L2_ABI_VERSION (2)
    __half* x01_full;       // [H0, W0, 64]
    __half* hd10_or_x14;    // [H1, W1, 128]
    __half* hd11_or_x15;    // [H1, W1, 128]
    __half* x11_full;       // [H1, W1, 128]
    __half* r2_buf0;        // [H2, W2, 192]
    __half* r2_buf1;        // [H2, W2, 192]
    __half* r2_buf2;        // [H2, W2, 192]
    __half* r2_buf3;        // [H2, W2, 192]
    __half* band_b;         // L2 band scratch
    __half* band_c;         // L2 band scratch
    __half* band_d;         // L2 band scratch
    __half* band_e;         // L2 band scratch
    void*   aux_stream;     // Optional secondary cudaStream_t
    void*   ev_fork;        // Pre-created cudaEvent_t for fork
    void*   ev_join;        // Pre-created cudaEvent_t for join
    int     H0;             // L1 height (>= 64, multiple of 32)
    int     W0;             // L1 width  (>= 64, multiple of 32)
};
static_assert(sizeof(GridNetWorkspaceV2) == 136, "GridNetWorkspaceV2 ABI must be 136 bytes");

static inline bool valid_ws_dims(int H0, int W0) {
    return H0 >= 64 && W0 >= 64 && (H0 % 32) == 0 && (W0 % 32) == 0;
}
static inline bool valid_ws_v2(const GridNetWorkspaceV2* WS) {
    return WS != nullptr
        && WS->struct_bytes == static_cast<uint32_t>(sizeof(GridNetWorkspaceV2))
        && WS->abi_version == GRIDNET_L2_ABI_VERSION
        && valid_ws_dims(WS->H0, WS->W0);
}
static inline GridNetWorkspaceV2 make_legacy_ws_v2(const GridNetWorkspace* WS) {
    GridNetWorkspaceV2 v2{};
    v2.struct_bytes = static_cast<uint32_t>(sizeof(GridNetWorkspaceV2));
    v2.abi_version  = GRIDNET_L2_ABI_VERSION;
    v2.x01_full     = WS->x01_full;
    v2.hd10_or_x14  = WS->hd10_or_x14;
    v2.hd11_or_x15  = WS->hd11_or_x15;
    v2.x11_full     = WS->x11_full;
    v2.r2_buf0      = WS->r2_buf0;
    v2.r2_buf1      = WS->r2_buf1;
    v2.r2_buf2      = WS->r2_buf2;
    v2.r2_buf3      = WS->r2_buf3;
    v2.band_b       = WS->band_b;
    v2.band_c       = WS->band_c;
    v2.band_d       = WS->band_d;
    v2.band_e       = WS->band_e;
    v2.aux_stream   = WS->aux_stream;
    v2.ev_fork      = WS->ev_fork;
    v2.ev_join      = WS->ev_join;
    v2.H0           = 544;
    v2.W0           = 960;
    return v2;
}
static inline int pick_r0_band_step(int H0, int W0) {
    if (H0 == 544 && W0 == 960) return 136; // exact untouched 1080p!
    const int64_t full_bytes = static_cast<int64_t>(H0) * static_cast<int64_t>(W0) * 128ll;
    if (full_bytes <= 18ll * 1024ll * 1024ll) return H0; // B=1 zero-halo in L2 (<=480p)!
    constexpr int64_t TARGET_BYTES = 16ll * 1024ll * 1024ll;
    int nb = static_cast<int>((full_bytes + TARGET_BYTES - 1) / TARGET_BYTES);
    if (nb < 1) nb = 1;
    int step = (((H0 + nb - 1) / nb) + 7) & ~7;
    if (step < 8) step = 8;
    if (step > H0) step = H0;
    return step;
}

// Dispatch flags bitmask:
//   bit 0 ( 1): use_wino_r0  (Winograd V4-BN64 on all Row 0 joined 128->64: X00, X04, X05)
//   bit 1 ( 2): use_wino_r1  (Winograd V4-BN64 on all Row 1 joined 256->128: X10, X11, X14, X15)
//   bit 2 ( 4): use_wino_x05 (Winograd V4-BN64 on X05 only)
//   bit 3 ( 8): use_wino_dec (Winograd V4-BN64 on X04 + X05)
//   bit 4 (16): use_wino_x00 (Winograd V4-BN64 on X00 only)
//   bit 5 (32): legacy_s2_bn64 (force legacy BN=64 stride-2 kernel for A/B testing)

static inline int clamp_i(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline bool flag_wino_x00(int flags)    { return (flags & (1 | 16)) != 0; }
static inline bool flag_wino_x04(int flags)    { return (flags & (1 | 8)) != 0; }
static inline bool flag_wino_x05(int flags)    { return (flags & (1 | 4 | 8)) != 0; }
static inline bool flag_wino_r1_enc(int flags) { return (flags & 2) != 0; }
static inline bool flag_wino_r1_dec(int flags) { return (flags & 2) != 0; }

// Helper dispatchers (Best-per-shape 3-CTA V0 / 4-CTA V1 Direct + Wino BN64)
static inline int pick_sw_shift(int ny, int flags) {
    if (flags & 32768) return 0;
    if ((ny & 3) == 0) return 2;
    if ((ny & 1) == 0) return 1;
    return 0;
}

template <bool PRE_PRELU, bool POST_PRELU, bool ADD_SKIP, bool DUAL_OUT>
static void launch_s1_single(
    const __half* x, const __half* w, const float* b, const __half* skip,
    __half* out_band, __half* out_full,
    int W_DIM, int CI, int CO, int y_lo, int y_hi, int y_out_base, int y_in_base,
    int y_valid_lo, int y_valid_hi, int y_skip_base, int y_core_lo, int y_core_hi,
    float sl_in, float sl_out, int flags, cudaStream_t st) {
    int bh = y_hi - y_lo;
    int nx = (W_DIM + 15) / 16;
    int ny = (bh + 7) / 8;
    int sw = pick_sw_shift(ny, flags);
    dim3 g(CO / 64, nx << sw, ny >> sw);
    if constexpr (!DUAL_OUT && (!ADD_SKIP || (!PRE_PRELU && !POST_PRELU))) {
        const bool use_4cta =
            (!(flags & 256) && ((CI == 128 && CO == 64) || (CI == 384 && CO == 192))) ||
            ((flags & 2048) && (CI == 64 && CO == 64)) ||
            ((flags & 4096) && (CI == 128 && CO == 128)) ||
            ((flags & 8192) && (CI == 256 && CO == 128)) ||
            ((flags & 16384) && (CI == 192 && CO == 192));
        if (use_4cta) {
            conv3x3_s1_bk32_4cta_kernel<false, PRE_PRELU, ADD_SKIP, POST_PRELU>
                <<<g, 128, SMEM_S1_4CTA, st>>>(x, nullptr, w, b, skip, out_band, W_DIM, CI, 0, CO,
                    y_lo, y_hi, y_out_base, y_in_base, 0, y_valid_lo, y_valid_hi, y_skip_base, sl_in, sl_out, sw);
            return;
        }
    }
    conv3x3_s1_bk32_halo_kernel<false, PRE_PRELU, ADD_SKIP, POST_PRELU, DUAL_OUT>
        <<<g, 128, SMEM_S1_3CTA, st>>>(x, nullptr, w, b, skip, out_band, out_full, W_DIM, CI, 0, CO,
            y_lo, y_hi, y_out_base, y_in_base, 0, y_valid_lo, y_valid_hi, y_skip_base, y_core_lo, y_core_hi, sl_in, sl_out, sw);
}

template <bool ADD_SKIP, bool DUAL_OUT>
static void launch_s1_joined(
    const __half* x0, const __half* x1, const __half* w_dir, const __half* u_wino, const float* b,
    const __half* skip, __half* out_band, __half* out_full,
    int W_DIM, int CI_HALF, int CO, int y_lo, int y_hi, int y_out_base, int y_in_base0, int y_in_base1,
    int y_valid_lo, int y_valid_hi, int y_skip_base, int y_core_lo, int y_core_hi,
    bool want_wino, int flags, cudaStream_t st) {
    int bh = y_hi - y_lo;
    if (want_wino && u_wino != nullptr && ((y_lo & 1) == 0)) {
        dim3 g((W_DIM + 23) / 24, (bh + 7) / 8, CO / 64);
        sm89_wino::wino_f2x2_bn64_kernel<sm89_wino::PRE_NONE, sm89_wino::PRE_NONE, true, true, ADD_SKIP, false, sm89_wino::POST_NONE, false, DUAL_OUT>
            <<<g, 256, sm89_wino::WINO_BN64_SMEM_BYTES, st>>>(
                x0, x1, u_wino, b, skip, nullptr, out_band,
                CI_HALF, CI_HALF, CO, W_DIM, y_lo, y_hi, y_out_base, y_in_base0, y_in_base1,
                y_valid_lo, y_valid_hi, y_skip_base, 0, 0.0f, 0.0f, 0.0f, out_full, y_core_lo, y_core_hi);
    } else {
        int nx = (W_DIM + 15) / 16;
        int ny = (bh + 7) / 8;
        int sw = pick_sw_shift(ny, flags);
        dim3 g(CO / 64, nx << sw, ny >> sw);
        if constexpr (!DUAL_OUT) {
            const bool use_4cta =
                (!(flags & 256) && ((CI_HALF == 64 && CO == 64) || (CI_HALF == 192 && CO == 192))) ||
                ((flags & 8192) && (CI_HALF == 128 && CO == 128));
            if (use_4cta) {
                conv3x3_s1_bk32_4cta_kernel<true, false, ADD_SKIP, false>
                    <<<g, 128, SMEM_S1_4CTA, st>>>(x0, x1, w_dir, b, skip, out_band, W_DIM, CI_HALF, CI_HALF, CO,
                        y_lo, y_hi, y_out_base, y_in_base0, y_in_base1, y_valid_lo, y_valid_hi, y_skip_base, 0.0f, 0.0f, sw);
                return;
            }
        }
        conv3x3_s1_bk32_halo_kernel<true, false, ADD_SKIP, false, DUAL_OUT>
            <<<g, 128, SMEM_S1_3CTA, st>>>(x0, x1, w_dir, b, skip, out_band, out_full, W_DIM, CI_HALF, CI_HALF, CO,
                y_lo, y_hi, y_out_base, y_in_base0, y_in_base1, y_valid_lo, y_valid_hi, y_skip_base, y_core_lo, y_core_hi, 0.0f, 0.0f, sw);
    }
}

static void launch_s2_down(
    const __half* x, const __half* w_bk16, const __half* w_poly, const float* b, __half* out,
    int W_in, int W_out, int CI, int CO,
    int y_out_lo, int y_out_hi, int y_out_base, int y_in_base, int y_valid_lo, int y_valid_hi,
    float sl_in, float sl_out, int flags, cudaStream_t st) {
    int bh = y_out_hi - y_out_lo;
    int nx = (W_out + 15) / 16, ny = (bh + 7) / 8;
    int sw = pick_sw_shift(ny, flags);
    dim3 g(CO / 64, nx << sw, ny >> sw);
    if ((flags & (1 << 19)) && w_poly != nullptr) {
        conv3x3_s2_bk32_poly_3cta_kernel<<<g, 128, SMEM_S2_POLY_3CTA, st>>>(
            x, w_poly, b, out, W_in, W_out, CI, CO,
            y_out_lo, y_out_hi, y_out_base, y_in_base, y_valid_lo, y_valid_hi, sl_in, sl_out, sw);
    } else {
        conv3x3_s2_bk16_halo_kernel<<<g, 128, SMEM_S2_BK16_HALO, st>>>(
            x, w_bk16, b, out, W_in, W_out, CI, CO,
            y_out_lo, y_out_hi, y_out_base, y_in_base, y_valid_lo, y_valid_hi, sl_in, sl_out, sw);
    }
}

static void launch_deconv_192_128(
    const __half* up_in, const __half* w_pk, const float* b, __half* u_buf,
    int H2, int W2, int W1,
    int u_y0, int u_y1, float alpha_in, float alpha_up, int /*flags*/, cudaStream_t st) {
    int iy_start = u_y0 >> 1;
    int iy_end = (u_y1 + 1) >> 1;
    if (iy_end > H2) iy_end = H2;
    dim3 g(8, (W2 + 15) / 16, (iy_end - iy_start + 7) / 8);
    deconv4x4_4cta_kernel<192, 128, true><<<g, 128, SMEM_DECONV_4CTA, st>>>(
        up_in, w_pk, b, u_buf, H2, W2, W1, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
}

static void launch_deconv_128_64(
    const __half* up_in, const __half* w_pk, const float* b, __half* u_buf,
    int H1, int W1, int W0,
    int u_y0, int u_y1, float alpha_in, float alpha_up, int /*flags*/, cudaStream_t st) {
    int iy_start = u_y0 >> 1;
    int iy_end = (u_y1 + 1) >> 1;
    if (iy_end > H1) iy_end = H1;
    dim3 g(4, (W1 + 15) / 16, (iy_end - iy_start + 7) / 8);
    deconv4x4_4cta_kernel<128, 64, true><<<g, 128, SMEM_DECONV_4CTA, st>>>(
        up_in, w_pk, b, u_buf, H1, W1, W0, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
}

static inline bool can_overlap(const GridNetWorkspaceV2* WS, int flags) {
    return (flags & (1 << 21)) && WS->aux_stream != nullptr && WS->ev_fork != nullptr && WS->ev_join != nullptr;
}
static inline cudaError_t fork_aux(const GridNetWorkspaceV2* WS, cudaStream_t st) {
    cudaError_t e = cudaEventRecord(reinterpret_cast<cudaEvent_t>(WS->ev_fork), st);
    if (e != cudaSuccess) return e;
    return cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(WS->aux_stream), reinterpret_cast<cudaEvent_t>(WS->ev_fork), 0);
}
static inline cudaError_t join_aux(const GridNetWorkspaceV2* WS, cudaStream_t st) {
    cudaError_t e = cudaEventRecord(reinterpret_cast<cudaEvent_t>(WS->ev_join), reinterpret_cast<cudaStream_t>(WS->aux_stream));
    if (e != cudaSuccess) return e;
    return cudaStreamWaitEvent(st, reinterpret_cast<cudaEvent_t>(WS->ev_join), 0);
}
static inline void record_first_err(cudaError_t& first, cudaError_t e) {
    if (first == cudaSuccess && e != cudaSuccess) first = e;
}

static cudaError_t cfg_smem(const void* fn, int bytes) {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return e;
    return cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
}

template <bool IS_JOINED, bool PRE_PRELU, bool ADD_SKIP, bool POST_PRELU, bool DUAL_OUT>
static cudaError_t cfg_s1_family() {
    return cfg_smem((const void*)conv3x3_s1_bk32_halo_kernel<IS_JOINED, PRE_PRELU, ADD_SKIP, POST_PRELU, DUAL_OUT>, SMEM_S1_3CTA);
}

}  // namespace gnet

// ============================================================================
// Exported C API (Zero-TRT, 100% CUDA-Graph Capture Safe)
// ============================================================================
extern "C" {

__declspec(dllexport) int gridnet_l2_init() {
    using namespace gnet;
    cudaError_t e = cudaSuccess;
    if ((e = cfg_smem((const void*)conv3x3_head_c16_kernel<false>, 36864)) != cudaSuccess) return (int)e;
    if ((e = cfg_smem((const void*)conv3x3_head_c16_kernel<true>,  36864)) != cudaSuccess) return (int)e;
    if ((e = cfg_smem((const void*)conv3x3_s2_bk16_halo_kernel, SMEM_S2_BK16_HALO)) != cudaSuccess) return (int)e;
    if ((e = cfg_smem((const void*)conv3x3_s2_bk32_poly_3cta_kernel, SMEM_S2_POLY_3CTA)) != cudaSuccess) return (int)e;
    if ((e = cfg_smem((const void*)deconv4x4_4cta_kernel<192, 128, true>, SMEM_DECONV_4CTA)) != cudaSuccess) return (int)e;
    if ((e = cfg_smem((const void*)deconv4x4_4cta_kernel<128, 64,  true>, SMEM_DECONV_4CTA)) != cudaSuccess) return (int)e;
    if ((e = sm89_wino::configure_wino_smem(sm89_wino::wino_f2x2_bn64_kernel<sm89_wino::PRE_NONE, sm89_wino::PRE_NONE, true, true, false, false, sm89_wino::POST_NONE, false, false>, sm89_wino::WINO_BN64_SMEM_BYTES)) != cudaSuccess) return (int)e;
    if ((e = sm89_wino::configure_wino_smem(sm89_wino::wino_f2x2_bn64_kernel<sm89_wino::PRE_NONE, sm89_wino::PRE_NONE, true, true, true,  false, sm89_wino::POST_NONE, false, false>, sm89_wino::WINO_BN64_SMEM_BYTES)) != cudaSuccess) return (int)e;
    if ((e = sm89_wino::configure_wino_smem(sm89_wino::wino_f2x2_bn64_kernel<sm89_wino::PRE_NONE, sm89_wino::PRE_NONE, true, true, true,  false, sm89_wino::POST_NONE, false, true >, sm89_wino::WINO_BN64_SMEM_BYTES)) != cudaSuccess) return (int)e;

    // 4-CTA/SM S1 V1 (all non-DUAL_OUT S1 families)
    if ((e = cfg_smem((const void*)conv3x3_s1_bk32_4cta_kernel<false, false, false, true>, SMEM_S1_4CTA)) != cudaSuccess) return (int)e;
    if ((e = cfg_smem((const void*)conv3x3_s1_bk32_4cta_kernel<false, true,  false, true>, SMEM_S1_4CTA)) != cudaSuccess) return (int)e;
    if ((e = cfg_smem((const void*)conv3x3_s1_bk32_4cta_kernel<false, false, true,  false>, SMEM_S1_4CTA)) != cudaSuccess) return (int)e;
    if ((e = cfg_smem((const void*)conv3x3_s1_bk32_4cta_kernel<true,  false, false, false>, SMEM_S1_4CTA)) != cudaSuccess) return (int)e;
    if ((e = cfg_smem((const void*)conv3x3_s1_bk32_4cta_kernel<true,  false, true,  false>, SMEM_S1_4CTA)) != cudaSuccess) return (int)e;

    // 3-CTA/SM S1 V0 families
    if ((e = cfg_s1_family<false, false, false, true,  false>()) != cudaSuccess) return (int)e;
    if ((e = cfg_s1_family<false, true,  false, true,  false>()) != cudaSuccess) return (int)e;
    if ((e = cfg_s1_family<false, false, true,  false, false>()) != cudaSuccess) return (int)e;
    if ((e = cfg_s1_family<false, false, true,  false, true >()) != cudaSuccess) return (int)e;
    if ((e = cfg_s1_family<true,  false, false, false, false>()) != cudaSuccess) return (int)e;
    if ((e = cfg_s1_family<true,  false, true,  false, false>()) != cudaSuccess) return (int)e;
    if ((e = cfg_s1_family<true,  false, true,  false, true >()) != cudaSuccess) return (int)e;
    return 0;
}

__declspec(dllexport) int gridnet_l2_abi_version(void) {
    return static_cast<int>(gnet::GRIDNET_L2_ABI_VERSION);
}

__declspec(dllexport) int gridnet_l2_workspace_v2_bytes(void) {
    return static_cast<int>(sizeof(gnet::GridNetWorkspaceV2));
}

// Stage 1: Row 0 Enc for core band [y0, y1) (0 <= y0 < y1 <= H0, even).
// Inputs: x0_band [y_in_lo..y_in_hi, W0, 16], x1_band [y_in_lo..y_in_hi, W0, 128]
// Writes: X01_full[y0..y1], h_d10[y0/2..y1/2], h_d11[y0/2..y1/2]
__declspec(dllexport) int gridnet_l2_stage1_band_v2(
    const void* x0_band, const void* x1_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int y0, int y1, int y_in_base, int x0_preact, int x1_preact, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!x0_band || !x1_band || !W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0, W1 = W0 >> 1;
    if (y0 < 0 || y1 > H0 || y0 >= y1 || (y0 & 1) != 0 || (y1 & 1) != 0) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (y0 == 0 && y1 == H0) {
        if (y_in_base != 0) return (int)cudaErrorInvalidValue;
        const int step = pick_r0_band_step(H0, W0);
        // 1-3. head.1 + head1.1 -> X00 (band_d)
        if (!(flags & 128) && step < H0) {
            for (int by = 0; by < H0; by += step) {
                const int by1 = (by + step < H0) ? (by + step) : H0;
                const int r_hh_lo = clamp_i(by - 1, 0, H0), r_hh_hi = clamp_i(by1 + 1, 0, H0);
                {
                    dim3 g((W0 + 31) / 32, (r_hh_hi - r_hh_lo + 7) / 8, 1);
                    if (x0_preact)
                        conv3x3_head_c16_kernel<false><<<g, 128, 36864, st>>>(
                            (const __half*)x0_band, W->w_head_1, W->b_head_1, WS->band_b,
                            W0, r_hh_lo, r_hh_hi, r_hh_lo, 0, 0, H0, W->s_head_0, W->s_head_2);
                    else
                        conv3x3_head_c16_kernel<true><<<g, 128, 36864, st>>>(
                            (const __half*)x0_band, W->w_head_1, W->b_head_1, WS->band_b,
                            W0, r_hh_lo, r_hh_hi, r_hh_lo, 0, 0, H0, W->s_head_0, W->s_head_2);
                }
                if (x1_preact)
                    launch_s1_single<false, true, false, false>((const __half*)x1_band, W->w_head1_1, W->b_head1_1, nullptr,
                        WS->band_c, nullptr, W0, 128, 64, r_hh_lo, r_hh_hi, r_hh_lo, 0, 0, H0, 0, 0, 0, 0.0f, W->s_head1_2, flags, st);
                else
                    launch_s1_single<true, true, false, false>((const __half*)x1_band, W->w_head1_1, W->b_head1_1, nullptr,
                        WS->band_c, nullptr, W0, 128, 64, r_hh_lo, r_hh_hi, r_hh_lo, 0, 0, H0, 0, 0, 0, W->s_head1_0, W->s_head1_2, flags, st);

                launch_s1_joined<false, false>(WS->band_b, WS->band_c, W->w_j_x00_dir, W->u_j_x00_wino, W->b_j_x00, nullptr,
                    WS->band_d, nullptr, W0, 64, 64, by, by1, 0, r_hh_lo, r_hh_lo, r_hh_lo, r_hh_hi, 0, 0, 0, flag_wino_x00(flags), flags, st);
            }
        } else {
            {
                dim3 g((W0 + 31) / 32, (H0 + 7) / 8, 1);
                if (x0_preact)
                    conv3x3_head_c16_kernel<false><<<g, 128, 36864, st>>>(
                        (const __half*)x0_band, W->w_head_1, W->b_head_1, WS->band_b,
                        W0, 0, H0, 0, 0, 0, H0, W->s_head_0, W->s_head_2);
                else
                    conv3x3_head_c16_kernel<true><<<g, 128, 36864, st>>>(
                        (const __half*)x0_band, W->w_head_1, W->b_head_1, WS->band_b,
                        W0, 0, H0, 0, 0, 0, H0, W->s_head_0, W->s_head_2);
            }
            if (x1_preact)
                launch_s1_single<false, true, false, false>((const __half*)x1_band, W->w_head1_1, W->b_head1_1, nullptr,
                    WS->band_c, nullptr, W0, 128, 64, 0, H0, 0, 0, 0, H0, 0, 0, 0, 0.0f, W->s_head1_2, flags, st);
            else
                launch_s1_single<true, true, false, false>((const __half*)x1_band, W->w_head1_1, W->b_head1_1, nullptr,
                    WS->band_c, nullptr, W0, 128, 64, 0, H0, 0, 0, 0, H0, 0, 0, 0, W->s_head1_0, W->s_head1_2, flags, st);
            launch_s1_joined<false, false>(WS->band_b, WS->band_c, W->w_j_x00_dir, W->u_j_x00_wino, W->b_j_x00, nullptr,
                WS->band_d, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, 0, H0, 0, 0, 0, flag_wino_x00(flags), flags, st);
        }

        // 4. down10.1(X00) -> hd10_or_x14
        launch_s2_down(WS->band_d, W->w_d10_1, W->w_d10_poly, W->b_d10_1, WS->hd10_or_x14,
            W0, W1, 64, 128, 0, H0 >> 1, 0, 0, 0, H0, W->s_d10_0, W->s_d10_2, flags, st);

        // 5-6. res01.1 -> X01 = res01.3 + X00 -> down11.1
        if (!(flags & 64) && step < H0) {
            for (int by = 0; by < H0; by += step) {
                int by1 = (by + step < H0) ? (by + step) : H0;
                int r1_lo = clamp_i((by - 1) & ~1, 0, H0), r1_hi = clamp_i(by1 + 1, 0, H0);
                launch_s1_single<true, true, false, false>(WS->band_d, W->w_res01_1, W->b_res01_1, nullptr,
                    WS->band_b, nullptr, W0, 64, 64, r1_lo, r1_hi, r1_lo, 0, 0, H0, 0, 0, 0, W->s_res01_0, W->s_res01_2, flags, st);
                launch_s1_single<false, false, true, false>(WS->band_b, W->w_res01_3, W->b_res01_3, WS->band_d,
                    WS->x01_full, nullptr, W0, 64, 64, by, by1, 0, r1_lo, r1_lo, r1_hi, 0, 0, 0, 0.0f, 0.0f, flags, st);
            }
        } else {
            launch_s1_single<true, true, false, false>(WS->band_d, W->w_res01_1, W->b_res01_1, nullptr,
                WS->band_b, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, H0, 0, 0, 0, W->s_res01_0, W->s_res01_2, flags, st);
            launch_s1_single<false, false, true, false>(WS->band_b, W->w_res01_3, W->b_res01_3, WS->band_d,
                WS->x01_full, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, H0, 0, 0, 0, 0.0f, 0.0f, flags, st);
        }
        launch_s2_down(WS->x01_full, W->w_d11_1, W->w_d11_poly, W->b_d11_1, WS->hd11_or_x15,
            W0, W1, 64, 128, 0, H0 >> 1, 0, 0, 0, H0, W->s_d11_0, W->s_d11_2, flags, st);
        return (int)cudaGetLastError();
    }

    const int r_x01_lo  = clamp_i(y0 - 1, 0, H0),          r_x01_hi  = clamp_i(y1 + 1, 0, H0);
    const int r_hr01_lo = clamp_i(y0 - 2, 0, H0),          r_hr01_hi = clamp_i(y1 + 2, 0, H0);
    const int r_x00_lo  = clamp_i((y0 - 3) & ~1, 0, H0),   r_x00_hi  = clamp_i((y1 + 4) & ~1, 0, H0);
    const int r_hh_lo   = clamp_i(r_x00_lo - 1, 0, H0),    r_hh_hi   = clamp_i(r_x00_hi + 1, 0, H0);
    const int r_in_lo   = clamp_i(r_hh_lo - 1, 0, H0),     r_in_hi   = clamp_i(r_hh_hi + 1, 0, H0);
    if (y_in_base < 0 || y_in_base > r_in_lo) return (int)cudaErrorInvalidValue;

    {
        dim3 g((W0 + 31) / 32, (r_hh_hi - r_hh_lo + 7) / 8, 1);
        if (x0_preact)
            conv3x3_head_c16_kernel<false><<<g, 128, 36864, st>>>(
                (const __half*)x0_band, W->w_head_1, W->b_head_1, WS->band_b,
                W0, r_hh_lo, r_hh_hi, r_hh_lo, y_in_base, r_in_lo, r_in_hi, W->s_head_0, W->s_head_2);
        else
            conv3x3_head_c16_kernel<true><<<g, 128, 36864, st>>>(
                (const __half*)x0_band, W->w_head_1, W->b_head_1, WS->band_b,
                W0, r_hh_lo, r_hh_hi, r_hh_lo, y_in_base, r_in_lo, r_in_hi, W->s_head_0, W->s_head_2);
    }
    if (x1_preact)
        launch_s1_single<false, true, false, false>((const __half*)x1_band, W->w_head1_1, W->b_head1_1, nullptr,
            WS->band_c, nullptr, W0, 128, 64, r_hh_lo, r_hh_hi, r_hh_lo, y_in_base, r_in_lo, r_in_hi, 0, 0, 0, 0.0f, W->s_head1_2, flags, st);
    else
        launch_s1_single<true, true, false, false>((const __half*)x1_band, W->w_head1_1, W->b_head1_1, nullptr,
            WS->band_c, nullptr, W0, 128, 64, r_hh_lo, r_hh_hi, r_hh_lo, y_in_base, r_in_lo, r_in_hi, 0, 0, 0, W->s_head1_0, W->s_head1_2, flags, st);

    launch_s1_joined<false, false>(WS->band_b, WS->band_c, W->w_j_x00_dir, W->u_j_x00_wino, W->b_j_x00, nullptr,
        WS->band_d, nullptr, W0, 64, 64, r_x00_lo, r_x00_hi, r_x00_lo, r_hh_lo, r_hh_lo, r_hh_lo, r_hh_hi, 0, 0, 0, flag_wino_x00(flags), flags, st);
    launch_s2_down(WS->band_d, W->w_d10_1, W->w_d10_poly, W->b_d10_1, WS->hd10_or_x14,
        W0, W1, 64, 128, y0 >> 1, y1 >> 1, 0, r_x00_lo, r_x00_lo, r_x00_hi, W->s_d10_0, W->s_d10_2, flags, st);
    launch_s1_single<true, true, false, false>(WS->band_d, W->w_res01_1, W->b_res01_1, nullptr,
        WS->band_b, nullptr, W0, 64, 64, r_hr01_lo, r_hr01_hi, r_hr01_lo, r_x00_lo, r_x00_lo, r_x00_hi, 0, 0, 0, W->s_res01_0, W->s_res01_2, flags, st);
    launch_s1_single<false, false, true, true>(WS->band_b, W->w_res01_3, W->b_res01_3, WS->band_d,
        WS->band_c, WS->x01_full, W0, 64, 64, r_x01_lo, r_x01_hi, r_x01_lo, r_hr01_lo, r_hr01_lo, r_hr01_hi, r_x00_lo, y0, y1, 0.0f, 0.0f, flags, st);
    launch_s2_down(WS->band_c, W->w_d11_1, W->w_d11_poly, W->b_d11_1, WS->hd11_or_x15,
        W0, W1, 64, 128, y0 >> 1, y1 >> 1, 0, r_x01_lo, r_x01_lo, r_x01_hi, W->s_d11_0, W->s_d11_2, flags, st);

    return (int)cudaGetLastError();
}

// Stage 2A: Row 1 Enc for core band [y0, y1) (0 <= y0 < y1 <= H1, even).
// Input: x2_band [y_in_base.., W1, 256]; reads h_d10 & h_d11 from WS
// Writes: x11_full[y0..y1], r2_buf0(h_d20)[y0/2..y1/2], r2_buf1(h_d21)[y0/2..y1/2]
__declspec(dllexport) int gridnet_l2_stage2a_band_v2(
    const void* x2_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int y0, int y1, int y_in_base, int x2_preact, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!x2_band || !W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0;
    const int H1 = H0 >> 1, W1 = W0 >> 1, W2 = W0 >> 2;
    if (y0 < 0 || y1 > H1 || y0 >= y1 || (y0 & 1) != 0 || (y1 & 1) != 0) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);

    const int r_x11_lo  = clamp_i((y0 - 1) & ~1, 0, H1),   r_x11_hi  = clamp_i((y1 + 2) & ~1, 0, H1);
    const int r_hr11_lo = clamp_i(r_x11_lo - 1, 0, H1),    r_hr11_hi = clamp_i(r_x11_hi + 1, 0, H1);
    const int r_x10_lo  = clamp_i((r_hr11_lo - 1) & ~1, 0, H1), r_x10_hi = clamp_i((r_hr11_hi + 2) & ~1, 0, H1);
    const int r_hh2_lo  = clamp_i(r_x10_lo - 1, 0, H1),    r_hh2_hi  = clamp_i(r_x10_hi + 1, 0, H1);
    const int r_in2_lo  = clamp_i(r_hh2_lo - 1, 0, H1),    r_in2_hi  = clamp_i(r_hh2_hi + 1, 0, H1);
    if (y_in_base < 0 || y_in_base > r_in2_lo) return (int)cudaErrorInvalidValue;

    // 1. head2.1(x2_band) -> band_b (h_h2 on r_hh2)
    if (x2_preact)
        launch_s1_single<false, true, false, false>((const __half*)x2_band, W->w_head2_1, W->b_head2_1, nullptr,
            WS->band_b, nullptr, W1, 256, 128, r_hh2_lo, r_hh2_hi, r_hh2_lo, y_in_base, r_in2_lo, r_in2_hi, 0, 0, 0, 0.0f, W->s_head2_2, flags, st);
    else
        launch_s1_single<true, true, false, false>((const __half*)x2_band, W->w_head2_1, W->b_head2_1, nullptr,
            WS->band_b, nullptr, W1, 256, 128, r_hh2_lo, r_hh2_hi, r_hh2_lo, y_in_base, r_in2_lo, r_in2_hi, 0, 0, 0, W->s_head2_0, W->s_head2_2, flags, st);

    // 2. X10 = joined(down10.3, head2.3)(hd10_full, h_h2) -> band_c (r_x10, even-aligned for 0.0 Wino seam!)
    launch_s1_joined<false, false>(WS->hd10_or_x14, WS->band_b, W->w_j_x10_dir, W->u_j_x10_wino, W->b_j_x10, nullptr,
        WS->band_c, nullptr, W1, 128, 128, r_x10_lo, r_x10_hi, r_x10_lo, 0, r_hh2_lo, r_hh2_lo, r_hh2_hi, 0, 0, 0, flag_wino_r1_enc(flags), flags, st);

    // 3. down20.1(X10) -> r2_buf0(h_d20)[y0/2..y1/2]
    launch_s2_down(WS->band_c, W->w_d20_1, W->w_d20_poly, W->b_d20_1, WS->r2_buf0,
        W1, W2, 128, 192, y0 >> 1, y1 >> 1, 0, r_x10_lo, r_x10_lo, r_x10_hi, W->s_d20_0, W->s_d20_2, flags, st);

    // 4. res11.1(X10) -> band_b (h_r11 on r_hr11)
    launch_s1_single<true, true, false, false>(WS->band_c, W->w_res11_1, W->b_res11_1, nullptr,
        WS->band_b, nullptr, W1, 128, 128, r_hr11_lo, r_hr11_hi, r_hr11_lo, r_x10_lo, r_x10_lo, r_x10_hi, 0, 0, 0, W->s_res11_0, W->s_res11_2, flags, st);

    // 5. X11 = joined(res11.3, down11.3)(h_r11, hd11_full) + X10 -> skip duplicate write when full-frame!
    if (y0 == 0 && y1 == H1) {
        launch_s1_joined<true, false>(WS->band_b, WS->hd11_or_x15, W->w_j_x11_dir, W->u_j_x11_wino, W->b_j_x11, WS->band_c,
            WS->x11_full, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, 0, H1, 0, 0, 0, flag_wino_r1_enc(flags), flags, st);
        launch_s2_down(WS->x11_full, W->w_d21_1, W->w_d21_poly, W->b_d21_1, WS->r2_buf1,
            W1, W2, 128, 192, 0, H1 >> 1, 0, 0, 0, H1, W->s_d21_0, W->s_d21_2, flags, st);
    } else {
        launch_s1_joined<true, true>(WS->band_b, WS->hd11_or_x15, W->w_j_x11_dir, W->u_j_x11_wino, W->b_j_x11, WS->band_c,
            WS->band_d, WS->x11_full, W1, 128, 128, r_x11_lo, r_x11_hi, r_x11_lo, r_hr11_lo, 0, r_hr11_lo, r_hr11_hi, r_x10_lo, y0, y1, flag_wino_r1_enc(flags), flags, st);
        launch_s2_down(WS->band_d, W->w_d21_1, W->w_d21_poly, W->b_d21_1, WS->r2_buf1,
            W1, W2, 128, 192, y0 >> 1, y1 >> 1, 0, r_x11_lo, r_x11_lo, r_x11_hi, W->s_d21_0, W->s_d21_2, flags, st);
    }

    return (int)cudaGetLastError();
}

// Async Row 2 head3.1(x3_full) -> r2_buf2 (can overlap with r1_post_head_full wave tails!)
__declspec(dllexport) int gridnet_l2_r2_head3_only_v2(
    const void* x3_full,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int x3_preact, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!x3_full || !W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int H2 = WS->H0 >> 2, W2 = WS->W0 >> 2;
    if (x3_preact)
        launch_s1_single<false, true, false, false>((const __half*)x3_full, W->w_head3_1, W->b_head3_1, nullptr,
            WS->r2_buf2, nullptr, W2, 384, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, 0.0f, W->s_head3_2, flags, st);
    else
        launch_s1_single<true, true, false, false>((const __half*)x3_full, W->w_head3_1, W->b_head3_1, nullptr,
            WS->r2_buf2, nullptr, W2, 384, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, W->s_head3_0, W->s_head3_2, flags, st);
    return (int)cudaGetLastError();
}

// Stage 2B: Row 2 Full (H2xW2, C=192, 0% halo, L2 ping-pong!)
// Input: x3_full [H2, W2, 384], reads h_d20 (r2_buf0) & h_d21 (r2_buf1)
// Output: X24 -> r2_buf0, X25 -> r2_buf1
__declspec(dllexport) int gridnet_l2_stage2b_row2_v2(
    const void* x3_full,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int x3_preact, int flags, void* stream_ptr) {
    using namespace gnet;
    if ((!x3_full && !(flags & (1 << 22))) || !W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int H2 = WS->H0 >> 2, W2 = WS->W0 >> 2;

    // 1. head3.1(x3) -> r2_buf2 (h_h3) unless precomputed asynchronously (flags & (1<<22))
    if (!(flags & (1 << 22))) {
        if (x3_preact)
            launch_s1_single<false, true, false, false>((const __half*)x3_full, W->w_head3_1, W->b_head3_1, nullptr,
                WS->r2_buf2, nullptr, W2, 384, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, 0.0f, W->s_head3_2, flags, st);
        else
            launch_s1_single<true, true, false, false>((const __half*)x3_full, W->w_head3_1, W->b_head3_1, nullptr,
                WS->r2_buf2, nullptr, W2, 384, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, W->s_head3_0, W->s_head3_2, flags, st);
    }

    // 2. X20 = joined(down20.3, head3.3)(h_d20=r2_buf0, h_h3=r2_buf2) -> r2_buf3 (X20)
    launch_s1_joined<false, false>(WS->r2_buf0, WS->r2_buf2, W->w_j_x20_dir, nullptr, W->b_j_x20, nullptr,
        WS->r2_buf3, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, 0, H2, 0, 0, 0, false, flags, st);

    // 3. res21.1(X20=r2_buf3) -> r2_buf0 (h_r21)
    launch_s1_single<true, true, false, false>(WS->r2_buf3, W->w_res21_1, W->b_res21_1, nullptr,
        WS->r2_buf0, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, W->s_res21_0, W->s_res21_2, flags, st);

    // 4. X21 = joined(res21.3, down21.3)(h_r21=r2_buf0, h_d21=r2_buf1) + X20(r2_buf3) -> r2_buf2 (X21)
    launch_s1_joined<true, false>(WS->r2_buf0, WS->r2_buf1, W->w_j_x21_dir, nullptr, W->b_j_x21, WS->r2_buf3,
        WS->r2_buf2, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, 0, H2, 0, 0, 0, false, flags, st);

    // 5. res24.1(X21=r2_buf2) -> r2_buf3 (h_r24)
    launch_s1_single<true, true, false, false>(WS->r2_buf2, W->w_res24_1, W->b_res24_1, nullptr,
        WS->r2_buf3, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, W->s_res24_0, W->s_res24_2, flags, st);

    // 6. X24 = res24.3(h_r24=r2_buf3) + X21(r2_buf2) -> r2_buf0 (X24!)
    launch_s1_single<false, false, true, false>(WS->r2_buf3, W->w_res24_3, W->b_res24_3, WS->r2_buf2,
        WS->r2_buf0, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, 0.0f, 0.0f, flags, st);

    // 7. res25.1(X24=r2_buf0) -> r2_buf3 (h_r25)
    launch_s1_single<true, true, false, false>(WS->r2_buf0, W->w_res25_1, W->b_res25_1, nullptr,
        WS->r2_buf3, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, W->s_res25_0, W->s_res25_2, flags, st);

    // 8. X25 = res25.3(h_r25=r2_buf3) + X24(r2_buf0) -> r2_buf1 (X25!)
    launch_s1_single<false, false, true, false>(WS->r2_buf3, W->w_res25_3, W->b_res25_3, WS->r2_buf0,
        WS->r2_buf1, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, 0.0f, 0.0f, flags, st);

    return (int)cudaGetLastError();
}

// Fused Stage 2B + Stage 2C (Full): overlaps Row 2 res25.1+res25.3 (aux, 3.19w) with Row 1 up14+res14+X14 (st, 8.5w)!
__declspec(dllexport) int gridnet_l2_stage2bc_fused_v2(
    const void* x3_full,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int x3_preact, int flags, void* stream_ptr) {
    using namespace gnet;
    if ((!x3_full && !(flags & (1 << 22))) || !W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int H0 = WS->H0, W0 = WS->W0;
    const int H1 = H0 >> 1, W1 = W0 >> 1, H2 = H0 >> 2, W2 = W0 >> 2;

    if (!(flags & (1 << 22))) {
        if (x3_preact)
            launch_s1_single<false, true, false, false>((const __half*)x3_full, W->w_head3_1, W->b_head3_1, nullptr,
                WS->r2_buf2, nullptr, W2, 384, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, 0.0f, W->s_head3_2, flags, st);
        else
            launch_s1_single<true, true, false, false>((const __half*)x3_full, W->w_head3_1, W->b_head3_1, nullptr,
                WS->r2_buf2, nullptr, W2, 384, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, W->s_head3_0, W->s_head3_2, flags, st);
    }
    launch_s1_joined<false, false>(WS->r2_buf0, WS->r2_buf2, W->w_j_x20_dir, nullptr, W->b_j_x20, nullptr,
        WS->r2_buf3, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, 0, H2, 0, 0, 0, false, flags, st);
    launch_s1_single<true, true, false, false>(WS->r2_buf3, W->w_res21_1, W->b_res21_1, nullptr,
        WS->r2_buf0, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, W->s_res21_0, W->s_res21_2, flags, st);
    launch_s1_joined<true, false>(WS->r2_buf0, WS->r2_buf1, W->w_j_x21_dir, nullptr, W->b_j_x21, WS->r2_buf3,
        WS->r2_buf2, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, 0, H2, 0, 0, 0, false, flags, st);
    launch_s1_single<true, true, false, false>(WS->r2_buf2, W->w_res24_1, W->b_res24_1, nullptr,
        WS->r2_buf3, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, W->s_res24_0, W->s_res24_2, flags, st);
    launch_s1_single<false, false, true, false>(WS->r2_buf3, W->w_res24_3, W->b_res24_3, WS->r2_buf2,
        WS->r2_buf0, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, 0.0f, 0.0f, flags, st);

    // X24 is ready in r2_buf0! Run res25.1+res25.3 (aux) CONCURRENTLY with up14+res14+X14 (st)!
    cudaError_t first_err = cudaGetLastError();
    if (first_err != cudaSuccess) return (int)first_err;
    const bool ovl = (WS->aux_stream != nullptr && WS->ev_fork != nullptr && WS->ev_join != nullptr);
    if (ovl) {
        cudaStream_t aux = reinterpret_cast<cudaStream_t>(WS->aux_stream);
        record_first_err(first_err, fork_aux(WS, st));
        if (first_err != cudaSuccess) return (int)first_err;
        launch_s1_single<true, true, false, false>(WS->r2_buf0, W->w_res25_1, W->b_res25_1, nullptr,
            WS->r2_buf3, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, W->s_res25_0, W->s_res25_2, flags, aux);
        launch_s1_single<false, false, true, false>(WS->r2_buf3, W->w_res25_3, W->b_res25_3, WS->r2_buf0,
            WS->r2_buf1, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, 0.0f, 0.0f, flags, aux);

        launch_deconv_192_128(WS->r2_buf0, W->w_up14_1, W->b_up14_1, WS->band_b, H2, W2, W1, 0, H1, W->s_up14_0, W->s_up14_2, flags, st);
        launch_s1_single<true, true, false, false>(WS->x11_full, W->w_res14_1, W->b_res14_1, nullptr,
            WS->band_c, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, H1, 0, 0, 0, W->s_res14_0, W->s_res14_2, flags, st);
        launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x14_dir, W->u_j_x14_wino, W->b_j_x14, WS->x11_full,
            WS->hd10_or_x14, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, 0, H1, 0, 0, 0, flag_wino_r1_dec(flags), flags, st);
        record_first_err(first_err, cudaGetLastError());
        record_first_err(first_err, join_aux(WS, st));
        if (first_err != cudaSuccess) return (int)first_err;

        // Now X25 (r2_buf1) and X14 (hd10_or_x14) are both ready! Overlap up15.1 (aux) || res15.1 (st)!
        record_first_err(first_err, fork_aux(WS, st));
        if (first_err != cudaSuccess) return (int)first_err;
        launch_deconv_192_128(WS->r2_buf1, W->w_up15_1, W->b_up15_1, WS->band_b, H2, W2, W1, 0, H1, W->s_up15_0, W->s_up15_2, flags, aux);
        launch_s1_single<true, true, false, false>(WS->hd10_or_x14, W->w_res15_1, W->b_res15_1, nullptr,
            WS->band_c, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, H1, 0, 0, 0, W->s_res15_0, W->s_res15_2, flags, st);
        record_first_err(first_err, cudaGetLastError());
        record_first_err(first_err, join_aux(WS, st));
        if (first_err != cudaSuccess) return (int)first_err;
        launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x15_dir, W->u_j_x15_wino, W->b_j_x15, WS->hd10_or_x14,
            WS->hd11_or_x15, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, 0, H1, 0, 0, 0, flag_wino_r1_dec(flags), flags, st);
    } else {
        launch_s1_single<true, true, false, false>(WS->r2_buf0, W->w_res25_1, W->b_res25_1, nullptr,
            WS->r2_buf3, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, W->s_res25_0, W->s_res25_2, flags, st);
        launch_s1_single<false, false, true, false>(WS->r2_buf3, W->w_res25_3, W->b_res25_3, WS->r2_buf0,
            WS->r2_buf1, nullptr, W2, 192, 192, 0, H2, 0, 0, 0, H2, 0, 0, 0, 0.0f, 0.0f, flags, st);
        launch_deconv_192_128(WS->r2_buf0, W->w_up14_1, W->b_up14_1, WS->band_b, H2, W2, W1, 0, H1, W->s_up14_0, W->s_up14_2, flags, st);
        launch_s1_single<true, true, false, false>(WS->x11_full, W->w_res14_1, W->b_res14_1, nullptr,
            WS->band_c, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, H1, 0, 0, 0, W->s_res14_0, W->s_res14_2, flags, st);
        launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x14_dir, W->u_j_x14_wino, W->b_j_x14, WS->x11_full,
            WS->hd10_or_x14, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, 0, H1, 0, 0, 0, flag_wino_r1_dec(flags), flags, st);
        launch_deconv_192_128(WS->r2_buf1, W->w_up15_1, W->b_up15_1, WS->band_b, H2, W2, W1, 0, H1, W->s_up15_0, W->s_up15_2, flags, st);
        launch_s1_single<true, true, false, false>(WS->hd10_or_x14, W->w_res15_1, W->b_res15_1, nullptr,
            WS->band_c, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, H1, 0, 0, 0, W->s_res15_0, W->s_res15_2, flags, st);
        launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x15_dir, W->u_j_x15_wino, W->b_j_x15, WS->hd10_or_x14,
            WS->hd11_or_x15, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, 0, H1, 0, 0, 0, flag_wino_r1_dec(flags), flags, st);
    }
    record_first_err(first_err, cudaGetLastError());
    return (int)first_err;
}

// Stage 2C: Row 1 Dec for core band [y0, y1) (0 <= y0 < y1 <= H1).
// Reads: X24 (r2_buf0), X25 (r2_buf1), X11 (x11_full)
// Writes: X14 (hd10_or_x14[y0..y1]), X15 (hd11_or_x15[y0..y1])
__declspec(dllexport) int gridnet_l2_stage2c_band_v2(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int y0, int y1, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0;
    const int H1 = H0 >> 1, W1 = W0 >> 1, H2 = H0 >> 2, W2 = W0 >> 2;
    if (y0 < 0 || y1 > H1 || y0 >= y1) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (y0 == 0 && y1 == H1) {
        cudaError_t first_err = cudaSuccess;
        if (can_overlap(WS, flags)) {
            cudaStream_t aux = reinterpret_cast<cudaStream_t>(WS->aux_stream);
            record_first_err(first_err, fork_aux(WS, st));
            if (first_err != cudaSuccess) return (int)first_err;
            launch_deconv_192_128(WS->r2_buf0, W->w_up14_1, W->b_up14_1, WS->band_b, H2, W2, W1, 0, H1, W->s_up14_0, W->s_up14_2, flags, aux);
            launch_s1_single<true, true, false, false>(WS->x11_full, W->w_res14_1, W->b_res14_1, nullptr,
                WS->band_c, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, H1, 0, 0, 0, W->s_res14_0, W->s_res14_2, flags, st);
            record_first_err(first_err, cudaGetLastError());
            record_first_err(first_err, join_aux(WS, st));
            if (first_err != cudaSuccess) return (int)first_err;
            launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x14_dir, W->u_j_x14_wino, W->b_j_x14, WS->x11_full,
                WS->hd10_or_x14, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, 0, H1, 0, 0, 0, flag_wino_r1_dec(flags), flags, st);
            record_first_err(first_err, cudaGetLastError());
            if (first_err != cudaSuccess) return (int)first_err;
            record_first_err(first_err, fork_aux(WS, st));
            if (first_err != cudaSuccess) return (int)first_err;
            launch_deconv_192_128(WS->r2_buf1, W->w_up15_1, W->b_up15_1, WS->band_b, H2, W2, W1, 0, H1, W->s_up15_0, W->s_up15_2, flags, aux);
            launch_s1_single<true, true, false, false>(WS->hd10_or_x14, W->w_res15_1, W->b_res15_1, nullptr,
                WS->band_c, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, H1, 0, 0, 0, W->s_res15_0, W->s_res15_2, flags, st);
            record_first_err(first_err, cudaGetLastError());
            record_first_err(first_err, join_aux(WS, st));
            if (first_err != cudaSuccess) return (int)first_err;
            launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x15_dir, W->u_j_x15_wino, W->b_j_x15, WS->hd10_or_x14,
                WS->hd11_or_x15, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, 0, H1, 0, 0, 0, flag_wino_r1_dec(flags), flags, st);
        } else {
            launch_deconv_192_128(WS->r2_buf0, W->w_up14_1, W->b_up14_1, WS->band_b, H2, W2, W1, 0, H1, W->s_up14_0, W->s_up14_2, flags, st);
            launch_s1_single<true, true, false, false>(WS->x11_full, W->w_res14_1, W->b_res14_1, nullptr,
                WS->band_c, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, H1, 0, 0, 0, W->s_res14_0, W->s_res14_2, flags, st);
            launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x14_dir, W->u_j_x14_wino, W->b_j_x14, WS->x11_full,
                WS->hd10_or_x14, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, 0, H1, 0, 0, 0, flag_wino_r1_dec(flags), flags, st);
            launch_deconv_192_128(WS->r2_buf1, W->w_up15_1, W->b_up15_1, WS->band_b, H2, W2, W1, 0, H1, W->s_up15_0, W->s_up15_2, flags, st);
            launch_s1_single<true, true, false, false>(WS->hd10_or_x14, W->w_res15_1, W->b_res15_1, nullptr,
                WS->band_c, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, H1, 0, 0, 0, W->s_res15_0, W->s_res15_2, flags, st);
            launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x15_dir, W->u_j_x15_wino, W->b_j_x15, WS->hd10_or_x14,
                WS->hd11_or_x15, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, 0, H1, 0, 0, 0, flag_wino_r1_dec(flags), flags, st);
        }
        record_first_err(first_err, cudaGetLastError());
        return (int)first_err;
    }

    const int r1_lo = clamp_i(y0 - 1, 0, H1), r1_hi = clamp_i(y1 + 1, 0, H1);
    const int r2_lo = clamp_i(y0 - 2, 0, H1), r2_hi = clamp_i(y1 + 2, 0, H1);
    const int r3_lo = clamp_i(y0 - 3, 0, H1), r3_hi = clamp_i(y1 + 3, 0, H1);

    launch_deconv_192_128(WS->r2_buf0, W->w_up14_1, W->b_up14_1, WS->band_b, H2, W2, W1, r3_lo, r3_hi, W->s_up14_0, W->s_up14_2, flags, st);
    launch_s1_single<true, true, false, false>(WS->x11_full, W->w_res14_1, W->b_res14_1, nullptr,
        WS->band_c, nullptr, W1, 128, 128, r3_lo, r3_hi, r3_lo, 0, 0, H1, 0, 0, 0, W->s_res14_0, W->s_res14_2, flags, st);
    launch_s1_joined<true, true>(WS->band_b, WS->band_c, W->w_j_x14_dir, W->u_j_x14_wino, W->b_j_x14, WS->x11_full,
        WS->band_d, WS->hd10_or_x14, W1, 128, 128, r2_lo, r2_hi, r2_lo, r3_lo, r3_lo, r3_lo, r3_hi, 0, y0, y1, flag_wino_r1_dec(flags), flags, st);
    launch_deconv_192_128(WS->r2_buf1, W->w_up15_1, W->b_up15_1, WS->band_b, H2, W2, W1, r1_lo, r1_hi, W->s_up15_0, W->s_up15_2, flags, st);
    launch_s1_single<true, true, false, false>(WS->band_d, W->w_res15_1, W->b_res15_1, nullptr,
        WS->band_c, nullptr, W1, 128, 128, r1_lo, r1_hi, r1_lo, r2_lo, r2_lo, r2_hi, 0, 0, 0, W->s_res15_0, W->s_res15_2, flags, st);
    launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x15_dir, W->u_j_x15_wino, W->b_j_x15, WS->band_d,
        WS->hd11_or_x15, nullptr, W1, 128, 128, y0, y1, 0, r1_lo, r1_lo, r1_lo, r1_hi, r2_lo, 0, 0, flag_wino_r1_dec(flags), flags, st);

    return (int)cudaGetLastError();
}

// Stage 3: Row 0 Dec + tail_prefix for coarse range [tf_lo, tf_hi) (0 <= tf_lo < tf_hi <= H0).
// Reads: X14 (hd10_or_x14), X15 (hd11_or_x15), X01 (x01_full)
// Writes: tail_feat[tf_lo..tf_hi] into out_ptr with base out_y_base (tf_lo for L2-chained band, 0 for full tail_feat!)
__declspec(dllexport) int gridnet_l2_stage3_band_v2(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int tf_lo, int tf_hi, void* out_ptr, int out_y_base, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!W || !valid_ws_v2(WS) || !out_ptr) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0;
    if (tf_lo < 0 || tf_hi > H0 || tf_lo >= tf_hi || out_y_base < 0 || out_y_base > tf_lo)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int H1 = H0 >> 1, W1 = W0 >> 1;

    const int r1_lo = clamp_i((tf_lo - 1) & ~1, 0, H0), r1_hi = clamp_i((tf_hi + 2) & ~1, 0, H0);
    const int r2_lo = clamp_i(r1_lo - 1, 0, H0),        r2_hi = clamp_i(r1_hi + 1, 0, H0);
    const int r3_lo = clamp_i((r2_lo - 1) & ~1, 0, H0), r3_hi = clamp_i((r2_hi + 2) & ~1, 0, H0);
    const int r4_lo = clamp_i(r3_lo - 1, 0, H0),        r4_hi = clamp_i(r3_hi + 1, 0, H0);

    launch_deconv_128_64(WS->hd10_or_x14, W->w_up04_1, W->b_up04_1, WS->band_b, H1, W1, W0, r4_lo, r4_hi, W->s_up04_0, W->s_up04_2, flags, st);
    launch_s1_single<true, true, false, false>(WS->x01_full, W->w_res04_1, W->b_res04_1, nullptr,
        WS->band_c, nullptr, W0, 64, 64, r4_lo, r4_hi, r4_lo, 0, 0, H0, 0, 0, 0, W->s_res04_0, W->s_res04_2, flags, st);
    launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x04_dir, W->u_j_x04_wino, W->b_j_x04, WS->x01_full,
        WS->band_d, nullptr, W0, 64, 64, r3_lo, r3_hi, r3_lo, r4_lo, r4_lo, r4_lo, r4_hi, 0, 0, 0, flag_wino_x04(flags), flags, st);
    launch_deconv_128_64(WS->hd11_or_x15, W->w_up05_1, W->b_up05_1, WS->band_b, H1, W1, W0, r2_lo, r2_hi, W->s_up05_0, W->s_up05_2, flags, st);
    launch_s1_single<true, true, false, false>(WS->band_d, W->w_res05_1, W->b_res05_1, nullptr,
        WS->band_c, nullptr, W0, 64, 64, r2_lo, r2_hi, r2_lo, r3_lo, r3_lo, r3_hi, 0, 0, 0, W->s_res05_0, W->s_res05_2, flags, st);
    launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x05_dir, W->u_j_x05_wino, W->b_j_x05, WS->band_d,
        WS->band_e, nullptr, W0, 64, 64, r1_lo, r1_hi, r1_lo, r2_lo, r2_lo, r2_lo, r2_hi, r3_lo, 0, 0, flag_wino_x05(flags), flags, st);
    launch_s1_single<false, true, false, false>(WS->band_e, W->w_tail_pre, W->b_tail_pre, nullptr,
        (__half*)out_ptr, nullptr, W0, 64, 64, tf_lo, tf_hi, out_y_base, r1_lo, r1_lo, r1_hi, 0, 0, 0, 0.0f, W->s_tail_pre, flags, st);

    return (int)cudaGetLastError();
}

// ============================================================================
// 1-Hop L2 Micro-Banded C Exports v2 (only 1-row halo = +1.8% FLOPs)
//   - All y0, y1 even -> exact 0-LSB bitwise parity vs unbanded B=(1,1,1)!
// ============================================================================

// 1A: head.1 + head1.1 -> X00 -> WS->band_e[y0..y1] (base 0)
__declspec(dllexport) int gridnet_l2_r0_head_band_v2(
    const void* x0_band, const void* x1_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int y0, int y1, int y_in_base, int x0_preact, int x1_preact, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!x0_band || !x1_band || !W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0;
    if (y0 < 0 || y1 > H0 || y0 >= y1 || (y0 & 1) != 0 || (y1 & 1) != 0) return (int)cudaErrorInvalidValue;
    const int r_hh_lo = clamp_i(y0 - 1, 0, H0),     r_hh_hi = clamp_i(y1 + 1, 0, H0);
    const int r_in_lo = clamp_i(r_hh_lo - 1, 0, H0), r_in_hi = clamp_i(r_hh_hi + 1, 0, H0);
    if (y_in_base < 0 || y_in_base > r_in_lo) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);

    {
        dim3 g((W0 + 31) / 32, (r_hh_hi - r_hh_lo + 7) / 8, 1);
        if (x0_preact)
            conv3x3_head_c16_kernel<false><<<g, 128, 36864, st>>>(
                (const __half*)x0_band, W->w_head_1, W->b_head_1, WS->band_b,
                W0, r_hh_lo, r_hh_hi, r_hh_lo, y_in_base, r_in_lo, r_in_hi, W->s_head_0, W->s_head_2);
        else
            conv3x3_head_c16_kernel<true><<<g, 128, 36864, st>>>(
                (const __half*)x0_band, W->w_head_1, W->b_head_1, WS->band_b,
                W0, r_hh_lo, r_hh_hi, r_hh_lo, y_in_base, r_in_lo, r_in_hi, W->s_head_0, W->s_head_2);
    }
    if (x1_preact)
        launch_s1_single<false, true, false, false>((const __half*)x1_band, W->w_head1_1, W->b_head1_1, nullptr,
            WS->band_c, nullptr, W0, 128, 64, r_hh_lo, r_hh_hi, r_hh_lo, y_in_base, r_in_lo, r_in_hi, 0, 0, 0, 0.0f, W->s_head1_2, flags, st);
    else
        launch_s1_single<true, true, false, false>((const __half*)x1_band, W->w_head1_1, W->b_head1_1, nullptr,
            WS->band_c, nullptr, W0, 128, 64, r_hh_lo, r_hh_hi, r_hh_lo, y_in_base, r_in_lo, r_in_hi, 0, 0, 0, W->s_head1_0, W->s_head1_2, flags, st);

    launch_s1_joined<false, false>(WS->band_b, WS->band_c, W->w_j_x00_dir, W->u_j_x00_wino, W->b_j_x00, nullptr,
        WS->band_e, nullptr, W0, 64, 64, y0, y1, 0, r_hh_lo, r_hh_lo, r_hh_lo, r_hh_hi, 0, 0, 0, flag_wino_x00(flags), flags, st);
    return (int)cudaGetLastError();
}

// 1B: res01.1(band_e) -> res01.3 + band_e -> x01_full[y0..y1] + down10.1(band_e) -> hd10_or_x14[y0/2..y1/2]
__declspec(dllexport) int gridnet_l2_r0_res01_band_v2(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int y0, int y1, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0, W1 = W0 >> 1;
    if (y0 < 0 || y1 > H0 || y0 >= y1 || (y0 & 1) != 0 || (y1 & 1) != 0) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int r1_lo = clamp_i(y0 - 1, 0, H0), r1_hi = clamp_i(y1 + 1, 0, H0);

    launch_s1_single<true, true, false, false>(WS->band_e, W->w_res01_1, W->b_res01_1, nullptr,
        WS->band_b, nullptr, W0, 64, 64, r1_lo, r1_hi, r1_lo, 0, 0, H0, 0, 0, 0, W->s_res01_0, W->s_res01_2, flags, st);
    launch_s1_single<false, false, true, false>(WS->band_b, W->w_res01_3, W->b_res01_3, WS->band_e,
        WS->x01_full, nullptr, W0, 64, 64, y0, y1, 0, r1_lo, r1_lo, r1_hi, 0, 0, 0, 0.0f, 0.0f, flags, st);
    launch_s2_down(WS->band_e, W->w_d10_1, W->w_d10_poly, W->b_d10_1, WS->hd10_or_x14,
        W0, W1, 64, 128, y0 >> 1, y1 >> 1, 0, 0, 0, H0, W->s_d10_0, W->s_d10_2, flags, st);
    return (int)cudaGetLastError();
}

// 1C: down11.1(x01_full) -> hd11_or_x15[0..H1]
__declspec(dllexport) int gridnet_l2_r0_down11_full_v2(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int flags, void* stream_ptr) {
    using namespace gnet;
    if (!W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int H0 = WS->H0, W0 = WS->W0, H1 = H0 >> 1, W1 = W0 >> 1;
    launch_s2_down(WS->x01_full, W->w_d11_1, W->w_d11_poly, W->b_d11_1, WS->hd11_or_x15,
        W0, W1, 64, 128, 0, H1, 0, 0, 0, H0, W->s_d11_0, W->s_d11_2, flags, st);
    return (int)cudaGetLastError();
}

// 2A-head: head2.1(x2_band) -> X10 -> WS->band_c[y0..y1] (base 0)
__declspec(dllexport) int gridnet_l2_r1_head_band_v2(
    const void* x2_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int y0, int y1, int y_in_base, int x2_preact, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!x2_band || !W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0;
    const int H1 = H0 >> 1, W1 = W0 >> 1;
    if (y0 < 0 || y1 > H1 || y0 >= y1 || (y0 & 1) != 0 || (y1 & 1) != 0) return (int)cudaErrorInvalidValue;
    const int r_hh2_lo = clamp_i(y0 - 1, 0, H1),       r_hh2_hi = clamp_i(y1 + 1, 0, H1);
    const int r_in2_lo = clamp_i(r_hh2_lo - 1, 0, H1), r_in2_hi = clamp_i(r_hh2_hi + 1, 0, H1);
    if (y_in_base < 0 || y_in_base > r_in2_lo) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (x2_preact)
        launch_s1_single<false, true, false, false>((const __half*)x2_band, W->w_head2_1, W->b_head2_1, nullptr,
            WS->band_b, nullptr, W1, 256, 128, r_hh2_lo, r_hh2_hi, r_hh2_lo, y_in_base, r_in2_lo, r_in2_hi, 0, 0, 0, 0.0f, W->s_head2_2, flags, st);
    else
        launch_s1_single<true, true, false, false>((const __half*)x2_band, W->w_head2_1, W->b_head2_1, nullptr,
            WS->band_b, nullptr, W1, 256, 128, r_hh2_lo, r_hh2_hi, r_hh2_lo, y_in_base, r_in2_lo, r_in2_hi, 0, 0, 0, W->s_head2_0, W->s_head2_2, flags, st);

    launch_s1_joined<false, false>(WS->hd10_or_x14, WS->band_b, W->w_j_x10_dir, W->u_j_x10_wino, W->b_j_x10, nullptr,
        WS->band_c, nullptr, W1, 128, 128, y0, y1, 0, 0, r_hh2_lo, r_hh2_lo, r_hh2_hi, 0, 0, 0, flag_wino_r1_enc(flags), flags, st);
    return (int)cudaGetLastError();
}

// 2A-rest: down20.1(band_c) -> r2_buf0, res11.1(band_c) -> band_b, X11 -> x11_full, down21.1(x11_full) -> r2_buf1 (full B=1, 0% halo!)
__declspec(dllexport) int gridnet_l2_r1_enc_rest_v2(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int flags, void* stream_ptr) {
    using namespace gnet;
    if (!W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int H0 = WS->H0, W0 = WS->W0;
    const int H1 = H0 >> 1, W1 = W0 >> 1, W2 = W0 >> 2;

    launch_s2_down(WS->band_c, W->w_d20_1, W->w_d20_poly, W->b_d20_1, WS->r2_buf0,
        W1, W2, 128, 192, 0, H1 >> 1, 0, 0, 0, H1, W->s_d20_0, W->s_d20_2, flags, st);
    launch_s1_single<true, true, false, false>(WS->band_c, W->w_res11_1, W->b_res11_1, nullptr,
        WS->band_b, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, H1, 0, 0, 0, W->s_res11_0, W->s_res11_2, flags, st);
    launch_s1_joined<true, false>(WS->band_b, WS->hd11_or_x15, W->w_j_x11_dir, W->u_j_x11_wino, W->b_j_x11, WS->band_c,
        WS->x11_full, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, 0, H1, 0, 0, 0, flag_wino_r1_enc(flags), flags, st);
    launch_s2_down(WS->x11_full, W->w_d21_1, W->w_d21_poly, W->b_d21_1, WS->r2_buf1,
        W1, W2, 128, 192, 0, H1 >> 1, 0, 0, 0, H1, W->s_d21_0, W->s_d21_2, flags, st);
    return (int)cudaGetLastError();
}

// 3A: up04.1(hd10_or_x14) + res04.1(x01_full) -> X04 -> WS->band_d[y0..y1] (base 0)
__declspec(dllexport) int gridnet_l2_r0_dec04_band_v2(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int y0, int y1, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0, H1 = H0 >> 1, W1 = W0 >> 1;
    if (y0 < 0 || y1 > H0 || y0 >= y1 || (y0 & 1) != 0 || (y1 & 1) != 0) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int r1_lo = clamp_i(y0 - 1, 0, H0), r1_hi = clamp_i(y1 + 1, 0, H0);

    launch_deconv_128_64(WS->hd10_or_x14, W->w_up04_1, W->b_up04_1, WS->band_b, H1, W1, W0, r1_lo, r1_hi, W->s_up04_0, W->s_up04_2, flags, st);
    launch_s1_single<true, true, false, false>(WS->x01_full, W->w_res04_1, W->b_res04_1, nullptr,
        WS->band_c, nullptr, W0, 64, 64, r1_lo, r1_hi, r1_lo, 0, 0, H0, 0, 0, 0, W->s_res04_0, W->s_res04_2, flags, st);
    launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x04_dir, W->u_j_x04_wino, W->b_j_x04, WS->x01_full,
        WS->band_d, nullptr, W0, 64, 64, y0, y1, 0, r1_lo, r1_lo, r1_lo, r1_hi, 0, 0, 0, flag_wino_x04(flags), flags, st);
    return (int)cudaGetLastError();
}

// 3B: up05.1(hd11_or_x15) + res05.1(band_d) -> X05 -> WS->band_e[y0..y1] (base 0)
__declspec(dllexport) int gridnet_l2_r0_dec05_band_v2(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int y0, int y1, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0, H1 = H0 >> 1, W1 = W0 >> 1;
    if (y0 < 0 || y1 > H0 || y0 >= y1 || (y0 & 1) != 0 || (y1 & 1) != 0) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int r1_lo = clamp_i(y0 - 1, 0, H0), r1_hi = clamp_i(y1 + 1, 0, H0);

    launch_deconv_128_64(WS->hd11_or_x15, W->w_up05_1, W->b_up05_1, WS->band_b, H1, W1, W0, r1_lo, r1_hi, W->s_up05_0, W->s_up05_2, flags, st);
    launch_s1_single<true, true, false, false>(WS->band_d, W->w_res05_1, W->b_res05_1, nullptr,
        WS->band_c, nullptr, W0, 64, 64, r1_lo, r1_hi, r1_lo, 0, 0, H0, 0, 0, 0, W->s_res05_0, W->s_res05_2, flags, st);
    launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x05_dir, W->u_j_x05_wino, W->b_j_x05, WS->band_d,
        WS->band_e, nullptr, W0, 64, 64, y0, y1, 0, r1_lo, r1_lo, r1_lo, r1_hi, 0, 0, 0, flag_wino_x05(flags), flags, st);
    return (int)cudaGetLastError();
}

// 3AB-Full: up04+res04 -> X04 (band_d[0..H0]) and up05+res05 -> X05 (band_e[0..H0]).
// Preserves exact 1080p cuts; B=1 full in L2 when single buffer <= 18 MiB; dynamic mult-of-8 bands otherwise!
__declspec(dllexport) int gridnet_l2_r0_dec_full_v2(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int flags, void* stream_ptr) {
    using namespace gnet;
    if (!W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int H0 = WS->H0, W0 = WS->W0, H1 = H0 >> 1, W1 = W0 >> 1;
    const bool is_1080p = (H0 == 544 && W0 == 960);
    const int step = pick_r0_band_step(H0, W0);

    if ((flags & 512) || (!is_1080p && step >= H0)) {
        cudaError_t first_err = cudaSuccess;
        if (can_overlap(WS, flags)) {
            cudaStream_t aux = reinterpret_cast<cudaStream_t>(WS->aux_stream);
            record_first_err(first_err, fork_aux(WS, st));
            if (first_err != cudaSuccess) return (int)first_err;
            launch_deconv_128_64(WS->hd10_or_x14, W->w_up04_1, W->b_up04_1, WS->band_b, H1, W1, W0, 0, H0, W->s_up04_0, W->s_up04_2, flags, aux);
            launch_s1_single<true, true, false, false>(WS->x01_full, W->w_res04_1, W->b_res04_1, nullptr,
                WS->band_c, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, H0, 0, 0, 0, W->s_res04_0, W->s_res04_2, flags, st);
            record_first_err(first_err, cudaGetLastError());
            record_first_err(first_err, join_aux(WS, st));
            if (first_err != cudaSuccess) return (int)first_err;
            launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x04_dir, W->u_j_x04_wino, W->b_j_x04, WS->x01_full,
                WS->band_d, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, 0, H0, 0, 0, 0, flag_wino_x04(flags), flags, st);
            record_first_err(first_err, cudaGetLastError());
            if (first_err != cudaSuccess) return (int)first_err;

            record_first_err(first_err, fork_aux(WS, st));
            if (first_err != cudaSuccess) return (int)first_err;
            launch_deconv_128_64(WS->hd11_or_x15, W->w_up05_1, W->b_up05_1, WS->band_b, H1, W1, W0, 0, H0, W->s_up05_0, W->s_up05_2, flags, aux);
            launch_s1_single<true, true, false, false>(WS->band_d, W->w_res05_1, W->b_res05_1, nullptr,
                WS->band_c, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, H0, 0, 0, 0, W->s_res05_0, W->s_res05_2, flags, st);
            record_first_err(first_err, cudaGetLastError());
            record_first_err(first_err, join_aux(WS, st));
            if (first_err != cudaSuccess) return (int)first_err;
            launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x05_dir, W->u_j_x05_wino, W->b_j_x05, WS->band_d,
                WS->band_e, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, 0, H0, 0, 0, 0, flag_wino_x05(flags), flags, st);
        } else {
            launch_deconv_128_64(WS->hd10_or_x14, W->w_up04_1, W->b_up04_1, WS->band_b, H1, W1, W0, 0, H0, W->s_up04_0, W->s_up04_2, flags, st);
            launch_s1_single<true, true, false, false>(WS->x01_full, W->w_res04_1, W->b_res04_1, nullptr,
                WS->band_c, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, H0, 0, 0, 0, W->s_res04_0, W->s_res04_2, flags, st);
            launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x04_dir, W->u_j_x04_wino, W->b_j_x04, WS->x01_full,
                WS->band_d, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, 0, H0, 0, 0, 0, flag_wino_x04(flags), flags, st);

            launch_deconv_128_64(WS->hd11_or_x15, W->w_up05_1, W->b_up05_1, WS->band_b, H1, W1, W0, 0, H0, W->s_up05_0, W->s_up05_2, flags, st);
            launch_s1_single<true, true, false, false>(WS->band_d, W->w_res05_1, W->b_res05_1, nullptr,
                WS->band_c, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, H0, 0, 0, 0, W->s_res05_0, W->s_res05_2, flags, st);
            launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x05_dir, W->u_j_x05_wino, W->b_j_x05, WS->band_d,
                WS->band_e, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, 0, H0, 0, 0, 0, flag_wino_x05(flags), flags, st);
        }
        record_first_err(first_err, cudaGetLastError());
        return (int)first_err;
    } else if (is_1080p) {
        // Exact multiple-of-8 bands: 3-band (184/184/176, +1 deconv CTA row) or 4-band (136/136/136/136, 32.3 MiB L2)
        const int cuts3[4] = {0, 184, 368, 544};
        const int cuts4[5] = {0, 136, 272, 408, 544};
        const int* cuts = (flags & 1024) ? cuts3 : cuts4;
        const int nb = (flags & 1024) ? 3 : 4;
        for (int b = 0; b < nb; ++b) {
            const int by = cuts[b], by1 = cuts[b + 1];
            const int r1_lo = clamp_i((by - 1) & ~1, 0, H0), r1_hi = clamp_i(by1 + 1, 0, H0);
            launch_deconv_128_64(WS->hd10_or_x14, W->w_up04_1, W->b_up04_1, WS->band_b, H1, W1, W0, r1_lo, r1_hi, W->s_up04_0, W->s_up04_2, flags, st);
            launch_s1_single<true, true, false, false>(WS->x01_full, W->w_res04_1, W->b_res04_1, nullptr,
                WS->band_c, nullptr, W0, 64, 64, r1_lo, r1_hi, r1_lo, 0, 0, H0, 0, 0, 0, W->s_res04_0, W->s_res04_2, flags, st);
            launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x04_dir, W->u_j_x04_wino, W->b_j_x04, WS->x01_full,
                WS->band_d, nullptr, W0, 64, 64, by, by1, 0, r1_lo, r1_lo, r1_lo, r1_hi, 0, 0, 0, flag_wino_x04(flags), flags, st);
        }
        for (int b = 0; b < nb; ++b) {
            const int by = cuts[b], by1 = cuts[b + 1];
            const int r1_lo = clamp_i((by - 1) & ~1, 0, H0), r1_hi = clamp_i(by1 + 1, 0, H0);
            launch_deconv_128_64(WS->hd11_or_x15, W->w_up05_1, W->b_up05_1, WS->band_b, H1, W1, W0, r1_lo, r1_hi, W->s_up05_0, W->s_up05_2, flags, st);
            launch_s1_single<true, true, false, false>(WS->band_d, W->w_res05_1, W->b_res05_1, nullptr,
                WS->band_c, nullptr, W0, 64, 64, r1_lo, r1_hi, r1_lo, 0, 0, H0, 0, 0, 0, W->s_res05_0, W->s_res05_2, flags, st);
            launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x05_dir, W->u_j_x05_wino, W->b_j_x05, WS->band_d,
                WS->band_e, nullptr, W0, 64, 64, by, by1, 0, r1_lo, r1_lo, r1_lo, r1_hi, 0, 0, 0, flag_wino_x05(flags), flags, st);
        }
    } else {
        for (int by = 0; by < H0; by += step) {
            const int by1 = (by + step < H0) ? (by + step) : H0;
            const int r1_lo = clamp_i((by - 1) & ~1, 0, H0), r1_hi = clamp_i(by1 + 1, 0, H0);
            launch_deconv_128_64(WS->hd10_or_x14, W->w_up04_1, W->b_up04_1, WS->band_b, H1, W1, W0, r1_lo, r1_hi, W->s_up04_0, W->s_up04_2, flags, st);
            launch_s1_single<true, true, false, false>(WS->x01_full, W->w_res04_1, W->b_res04_1, nullptr,
                WS->band_c, nullptr, W0, 64, 64, r1_lo, r1_hi, r1_lo, 0, 0, H0, 0, 0, 0, W->s_res04_0, W->s_res04_2, flags, st);
            launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x04_dir, W->u_j_x04_wino, W->b_j_x04, WS->x01_full,
                WS->band_d, nullptr, W0, 64, 64, by, by1, 0, r1_lo, r1_lo, r1_lo, r1_hi, 0, 0, 0, flag_wino_x04(flags), flags, st);
        }
        for (int by = 0; by < H0; by += step) {
            const int by1 = (by + step < H0) ? (by + step) : H0;
            const int r1_lo = clamp_i((by - 1) & ~1, 0, H0), r1_hi = clamp_i(by1 + 1, 0, H0);
            launch_deconv_128_64(WS->hd11_or_x15, W->w_up05_1, W->b_up05_1, WS->band_b, H1, W1, W0, r1_lo, r1_hi, W->s_up05_0, W->s_up05_2, flags, st);
            launch_s1_single<true, true, false, false>(WS->band_d, W->w_res05_1, W->b_res05_1, nullptr,
                WS->band_c, nullptr, W0, 64, 64, r1_lo, r1_hi, r1_lo, 0, 0, H0, 0, 0, 0, W->s_res05_0, W->s_res05_2, flags, st);
            launch_s1_joined<true, false>(WS->band_b, WS->band_c, W->w_j_x05_dir, W->u_j_x05_wino, W->b_j_x05, WS->band_d,
                WS->band_e, nullptr, W0, 64, 64, by, by1, 0, r1_lo, r1_lo, r1_lo, r1_hi, 0, 0, 0, flag_wino_x05(flags), flags, st);
        }
    }
    return (int)cudaGetLastError();
}

// 3C: tail_pre(band_e) -> out_ptr[tf_lo..tf_hi] with base out_y_base
__declspec(dllexport) int gridnet_l2_r0_tail_pre_band_v2(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int tf_lo, int tf_hi, void* out_ptr, int out_y_base, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!W || !valid_ws_v2(WS) || !out_ptr) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0;
    if (tf_lo < 0 || tf_hi > H0 || tf_lo >= tf_hi || out_y_base < 0 || out_y_base > tf_lo)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    launch_s1_single<false, true, false, false>(WS->band_e, W->w_tail_pre, W->b_tail_pre, nullptr,
        (__half*)out_ptr, nullptr, W0, 64, 64, tf_lo, tf_hi, out_y_base, 0, 0, H0, 0, 0, 0, 0.0f, W->s_tail_pre, flags, st);
    return (int)cudaGetLastError();
}

// ============================================================================
// 0%-CTA-Waste 1-Hop Gather->Head L2 Chaining Exports v2
// ============================================================================

// L1 1-Hop: head.1(x0_band) -> band_b[y0..y1] (base 0), head1.1(x1_band) -> band_c[y0..y1] (base 0)
__declspec(dllexport) int gridnet_l2_r0_head0_band_v2(
    const void* x0_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int y0, int y1, int y_in_base, int x0_preact, void* stream_ptr) {
    using namespace gnet;
    if (!x0_band || !W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0;
    if (y0 < 0 || y1 > H0 || y0 >= y1) return (int)cudaErrorInvalidValue;
    const int r_in_lo = clamp_i(y0 - 1, 0, H0), r_in_hi = clamp_i(y1 + 1, 0, H0);
    if (y_in_base < 0 || y_in_base > r_in_lo) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 g((W0 + 31) / 32, (y1 - y0 + 7) / 8, 1);
    if (x0_preact)
        conv3x3_head_c16_kernel<false><<<g, 128, 36864, st>>>(
            (const __half*)x0_band, W->w_head_1, W->b_head_1, WS->band_b,
            W0, y0, y1, 0, y_in_base, r_in_lo, r_in_hi, W->s_head_0, W->s_head_2);
    else
        conv3x3_head_c16_kernel<true><<<g, 128, 36864, st>>>(
            (const __half*)x0_band, W->w_head_1, W->b_head_1, WS->band_b,
            W0, y0, y1, 0, y_in_base, r_in_lo, r_in_hi, W->s_head_0, W->s_head_2);
    return (int)cudaGetLastError();
}

__declspec(dllexport) int gridnet_l2_r0_head1_band_v2(
    const void* x1_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int y0, int y1, int y_in_base, int x1_preact, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!x1_band || !W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0;
    if (y0 < 0 || y1 > H0 || y0 >= y1) return (int)cudaErrorInvalidValue;
    const int r_in_lo = clamp_i(y0 - 1, 0, H0), r_in_hi = clamp_i(y1 + 1, 0, H0);
    if (y_in_base < 0 || y_in_base > r_in_lo) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (x1_preact)
        launch_s1_single<false, true, false, false>((const __half*)x1_band, W->w_head1_1, W->b_head1_1, nullptr,
            WS->band_c, nullptr, W0, 128, 64, y0, y1, 0, y_in_base, r_in_lo, r_in_hi, 0, 0, 0, 0.0f, W->s_head1_2, flags, st);
    else
        launch_s1_single<true, true, false, false>((const __half*)x1_band, W->w_head1_1, W->b_head1_1, nullptr,
            WS->band_c, nullptr, W0, 128, 64, y0, y1, 0, y_in_base, r_in_lo, r_in_hi, 0, 0, 0, W->s_head1_0, W->s_head1_2, flags, st);
    return (int)cudaGetLastError();
}

__declspec(dllexport) int gridnet_l2_r0_head_only_band_v2(
    const void* x0_band, const void* x1_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int y0, int y1, int y_in_base, int x0_preact, int x1_preact, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!x0_band || !x1_band || !W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0;
    if (y0 < 0 || y1 > H0 || y0 >= y1) return (int)cudaErrorInvalidValue;
    const int r_in_lo = clamp_i(y0 - 1, 0, H0), r_in_hi = clamp_i(y1 + 1, 0, H0);
    if (y_in_base < 0 || y_in_base > r_in_lo) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    {
        dim3 g((W0 + 31) / 32, (y1 - y0 + 7) / 8, 1);
        if (x0_preact)
            conv3x3_head_c16_kernel<false><<<g, 128, 36864, st>>>(
                (const __half*)x0_band, W->w_head_1, W->b_head_1, WS->band_b,
                W0, y0, y1, 0, y_in_base, r_in_lo, r_in_hi, W->s_head_0, W->s_head_2);
        else
            conv3x3_head_c16_kernel<true><<<g, 128, 36864, st>>>(
                (const __half*)x0_band, W->w_head_1, W->b_head_1, WS->band_b,
                W0, y0, y1, 0, y_in_base, r_in_lo, r_in_hi, W->s_head_0, W->s_head_2);
    }
    if (x1_preact)
        launch_s1_single<false, true, false, false>((const __half*)x1_band, W->w_head1_1, W->b_head1_1, nullptr,
            WS->band_c, nullptr, W0, 128, 64, y0, y1, 0, y_in_base, r_in_lo, r_in_hi, 0, 0, 0, 0.0f, W->s_head1_2, flags, st);
    else
        launch_s1_single<true, true, false, false>((const __half*)x1_band, W->w_head1_1, W->b_head1_1, nullptr,
            WS->band_c, nullptr, W0, 128, 64, y0, y1, 0, y_in_base, r_in_lo, r_in_hi, 0, 0, 0, W->s_head1_0, W->s_head1_2, flags, st);
    return (int)cudaGetLastError();
}

// L1 Post-Head Full: X00(band_b, band_c) -> band_d, down10, res01 (dynamic L2-banded if !(flags&64)), down11
__declspec(dllexport) int gridnet_l2_r0_post_head_full_v2(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int flags, void* stream_ptr) {
    using namespace gnet;
    if (!W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int H0 = WS->H0, W0 = WS->W0, W1 = W0 >> 1;
    const int step = pick_r0_band_step(H0, W0);
    cudaError_t first_err = cudaSuccess;
    launch_s1_joined<false, false>(WS->band_b, WS->band_c, W->w_j_x00_dir, W->u_j_x00_wino, W->b_j_x00, nullptr,
        WS->band_d, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, 0, H0, 0, 0, 0, flag_wino_x00(flags), flags, st);
    record_first_err(first_err, cudaGetLastError());
    if (first_err != cudaSuccess) return (int)first_err;
    const bool ovl = can_overlap(WS, flags);
    if (ovl) {
        cudaStream_t aux = reinterpret_cast<cudaStream_t>(WS->aux_stream);
        record_first_err(first_err, fork_aux(WS, st));
        if (first_err != cudaSuccess) return (int)first_err;
        launch_s2_down(WS->band_d, W->w_d10_1, W->w_d10_poly, W->b_d10_1, WS->hd10_or_x14,
            W0, W1, 64, 128, 0, H0 >> 1, 0, 0, 0, H0, W->s_d10_0, W->s_d10_2, flags, aux);
    } else {
        launch_s2_down(WS->band_d, W->w_d10_1, W->w_d10_poly, W->b_d10_1, WS->hd10_or_x14,
            W0, W1, 64, 128, 0, H0 >> 1, 0, 0, 0, H0, W->s_d10_0, W->s_d10_2, flags, st);
    }
    if (!(flags & 64) && step < H0) {
        for (int by = 0; by < H0; by += step) {
            int by1 = (by + step < H0) ? (by + step) : H0;
            int r1_lo = clamp_i((by - 1) & ~1, 0, H0), r1_hi = clamp_i(by1 + 1, 0, H0);
            launch_s1_single<true, true, false, false>(WS->band_d, W->w_res01_1, W->b_res01_1, nullptr,
                WS->band_b, nullptr, W0, 64, 64, r1_lo, r1_hi, r1_lo, 0, 0, H0, 0, 0, 0, W->s_res01_0, W->s_res01_2, flags, st);
            launch_s1_single<false, false, true, false>(WS->band_b, W->w_res01_3, W->b_res01_3, WS->band_d,
                WS->x01_full, nullptr, W0, 64, 64, by, by1, 0, r1_lo, r1_lo, r1_hi, 0, 0, 0, 0.0f, 0.0f, flags, st);
        }
    } else {
        launch_s1_single<true, true, false, false>(WS->band_d, W->w_res01_1, W->b_res01_1, nullptr,
            WS->band_b, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, H0, 0, 0, 0, W->s_res01_0, W->s_res01_2, flags, st);
        launch_s1_single<false, false, true, false>(WS->band_b, W->w_res01_3, W->b_res01_3, WS->band_d,
            WS->x01_full, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, H0, 0, 0, 0, 0.0f, 0.0f, flags, st);
    }
    record_first_err(first_err, cudaGetLastError());
    if (ovl) record_first_err(first_err, join_aux(WS, st));
    if (first_err != cudaSuccess) return (int)first_err;
    if (ovl && (flags & (1 << 26))) {
        cudaStream_t aux = reinterpret_cast<cudaStream_t>(WS->aux_stream);
        record_first_err(first_err, fork_aux(WS, st));
        if (first_err != cudaSuccess) return (int)first_err;
        launch_s2_down(WS->x01_full, W->w_d11_1, W->w_d11_poly, W->b_d11_1, WS->hd11_or_x15,
            W0, W1, 64, 128, 0, H0 >> 1, 0, 0, 0, H0, W->s_d11_0, W->s_d11_2, flags, aux);
        record_first_err(first_err, cudaGetLastError());
        record_first_err(first_err, cudaEventRecord(reinterpret_cast<cudaEvent_t>(WS->ev_join), aux));
    } else {
        launch_s2_down(WS->x01_full, W->w_d11_1, W->w_d11_poly, W->b_d11_1, WS->hd11_or_x15,
            W0, W1, 64, 128, 0, H0 >> 1, 0, 0, 0, H0, W->s_d11_0, W->s_d11_2, flags, st);
        record_first_err(first_err, cudaGetLastError());
    }
    return (int)first_err;
}

// L1 Post-X00 Full (for 2-hop gather->head->X00 in band_e!): down10, res01, down11
__declspec(dllexport) int gridnet_l2_r0_post_x00_full_v2(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int flags, void* stream_ptr) {
    using namespace gnet;
    if (!W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int H0 = WS->H0, W0 = WS->W0, W1 = W0 >> 1;
    const int step = pick_r0_band_step(H0, W0);
    launch_s2_down(WS->band_e, W->w_d10_1, W->w_d10_poly, W->b_d10_1, WS->hd10_or_x14,
        W0, W1, 64, 128, 0, H0 >> 1, 0, 0, 0, H0, W->s_d10_0, W->s_d10_2, flags, st);
    if (!(flags & 64) && step < H0) {
        for (int by = 0; by < H0; by += step) {
            int by1 = (by + step < H0) ? (by + step) : H0;
            int r1_lo = clamp_i((by - 1) & ~1, 0, H0), r1_hi = clamp_i(by1 + 1, 0, H0);
            launch_s1_single<true, true, false, false>(WS->band_e, W->w_res01_1, W->b_res01_1, nullptr,
                WS->band_b, nullptr, W0, 64, 64, r1_lo, r1_hi, r1_lo, 0, 0, H0, 0, 0, 0, W->s_res01_0, W->s_res01_2, flags, st);
            launch_s1_single<false, false, true, false>(WS->band_b, W->w_res01_3, W->b_res01_3, WS->band_e,
                WS->x01_full, nullptr, W0, 64, 64, by, by1, 0, r1_lo, r1_lo, r1_hi, 0, 0, 0, 0.0f, 0.0f, flags, st);
        }
    } else {
        launch_s1_single<true, true, false, false>(WS->band_e, W->w_res01_1, W->b_res01_1, nullptr,
            WS->band_b, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, H0, 0, 0, 0, W->s_res01_0, W->s_res01_2, flags, st);
        launch_s1_single<false, false, true, false>(WS->band_b, W->w_res01_3, W->b_res01_3, WS->band_e,
            WS->x01_full, nullptr, W0, 64, 64, 0, H0, 0, 0, 0, H0, 0, 0, 0, 0.0f, 0.0f, flags, st);
    }
    launch_s2_down(WS->x01_full, W->w_d11_1, W->w_d11_poly, W->b_d11_1, WS->hd11_or_x15,
        W0, W1, 64, 128, 0, H0 >> 1, 0, 0, 0, H0, W->s_d11_0, W->s_d11_2, flags, st);
    return (int)cudaGetLastError();
}

// L2 1-Hop: head2.1(x2_band) -> band_b[y0..y1] (base 0)
__declspec(dllexport) int gridnet_l2_r1_head_only_band_v2(
    const void* x2_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int y0, int y1, int y_in_base, int x2_preact, int flags, void* stream_ptr) {
    using namespace gnet;
    if (!x2_band || !W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    const int H0 = WS->H0, W0 = WS->W0;
    const int H1 = H0 >> 1, W1 = W0 >> 1;
    if (y0 < 0 || y1 > H1 || y0 >= y1) return (int)cudaErrorInvalidValue;
    const int r_in_lo = clamp_i(y0 - 1, 0, H1), r_in_hi = clamp_i(y1 + 1, 0, H1);
    if (y_in_base < 0 || y_in_base > r_in_lo) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (x2_preact)
        launch_s1_single<false, true, false, false>((const __half*)x2_band, W->w_head2_1, W->b_head2_1, nullptr,
            WS->band_b, nullptr, W1, 256, 128, y0, y1, 0, y_in_base, r_in_lo, r_in_hi, 0, 0, 0, 0.0f, W->s_head2_2, flags, st);
    else
        launch_s1_single<true, true, false, false>((const __half*)x2_band, W->w_head2_1, W->b_head2_1, nullptr,
            WS->band_b, nullptr, W1, 256, 128, y0, y1, 0, y_in_base, r_in_lo, r_in_hi, 0, 0, 0, W->s_head2_0, W->s_head2_2, flags, st);
    return (int)cudaGetLastError();
}

// L2 Post-Head Full: X10(hd10, band_b) -> band_c, down20, res11, X11, down21
__declspec(dllexport) int gridnet_l2_r1_post_head_full_v2(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspaceV2* WS,
    int flags, void* stream_ptr) {
    using namespace gnet;
    if (!W || !valid_ws_v2(WS)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int H0 = WS->H0, W0 = WS->W0;
    const int H1 = H0 >> 1, W1 = W0 >> 1, W2 = W0 >> 2;
    cudaError_t first_err = cudaSuccess;
    launch_s1_joined<false, false>(WS->hd10_or_x14, WS->band_b, W->w_j_x10_dir, W->u_j_x10_wino, W->b_j_x10, nullptr,
        WS->band_c, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, 0, H1, 0, 0, 0, flag_wino_r1_enc(flags), flags, st);
    record_first_err(first_err, cudaGetLastError());
    const bool ovl = can_overlap(WS, flags);
    if (ovl && (flags & (1 << 26))) {
        record_first_err(first_err, cudaStreamWaitEvent(st, reinterpret_cast<cudaEvent_t>(WS->ev_join), 0));
    }
    if (first_err != cudaSuccess) return (int)first_err;
    if (ovl) {
        cudaStream_t aux = reinterpret_cast<cudaStream_t>(WS->aux_stream);
        record_first_err(first_err, fork_aux(WS, st));
        if (first_err != cudaSuccess) return (int)first_err;
        launch_s2_down(WS->band_c, W->w_d20_1, W->w_d20_poly, W->b_d20_1, WS->r2_buf0,
            W1, W2, 128, 192, 0, H1 >> 1, 0, 0, 0, H1, W->s_d20_0, W->s_d20_2, flags, aux);
    } else {
        launch_s2_down(WS->band_c, W->w_d20_1, W->w_d20_poly, W->b_d20_1, WS->r2_buf0,
            W1, W2, 128, 192, 0, H1 >> 1, 0, 0, 0, H1, W->s_d20_0, W->s_d20_2, flags, st);
    }
    launch_s1_single<true, true, false, false>(WS->band_c, W->w_res11_1, W->b_res11_1, nullptr,
        WS->band_b, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, H1, 0, 0, 0, W->s_res11_0, W->s_res11_2, flags, st);
    launch_s1_joined<true, false>(WS->band_b, WS->hd11_or_x15, W->w_j_x11_dir, W->u_j_x11_wino, W->b_j_x11, WS->band_c,
        WS->x11_full, nullptr, W1, 128, 128, 0, H1, 0, 0, 0, 0, H1, 0, 0, 0, flag_wino_r1_enc(flags), flags, st);
    launch_s2_down(WS->x11_full, W->w_d21_1, W->w_d21_poly, W->b_d21_1, WS->r2_buf1,
        W1, W2, 128, 192, 0, H1 >> 1, 0, 0, 0, H1, W->s_d21_0, W->s_d21_2, flags, st);
    record_first_err(first_err, cudaGetLastError());
    if (ovl) record_first_err(first_err, join_aux(WS, st));
    return (int)first_err;
}

// ============================================================================
// Backward-Compatible Legacy 120-Byte Workspace C Exports (fixed 1080p 544x960)
// ============================================================================
__declspec(dllexport) int gridnet_l2_stage1_band(
    const void* x0_band, const void* x1_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int y0, int y1, int y_in_base, int x0_preact, int x1_preact, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_stage1_band_v2(x0_band, x1_band, W, &v2, y0, y1, y_in_base, x0_preact, x1_preact, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_stage2a_band(
    const void* x2_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int y0, int y1, int y_in_base, int x2_preact, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_stage2a_band_v2(x2_band, W, &v2, y0, y1, y_in_base, x2_preact, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r2_head3_only(
    const void* x3_full,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int x3_preact, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r2_head3_only_v2(x3_full, W, &v2, x3_preact, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_stage2b_row2(
    const void* x3_full,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int x3_preact, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_stage2b_row2_v2(x3_full, W, &v2, x3_preact, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_stage2bc_fused(
    const void* x3_full,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int x3_preact, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_stage2bc_fused_v2(x3_full, W, &v2, x3_preact, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_stage2c_band(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int y0, int y1, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_stage2c_band_v2(W, &v2, y0, y1, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_stage3_band(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int tf_lo, int tf_hi, void* out_ptr, int out_y_base, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_stage3_band_v2(W, &v2, tf_lo, tf_hi, out_ptr, out_y_base, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r0_head_band(
    const void* x0_band, const void* x1_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int y0, int y1, int y_in_base, int x0_preact, int x1_preact, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r0_head_band_v2(x0_band, x1_band, W, &v2, y0, y1, y_in_base, x0_preact, x1_preact, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r0_res01_band(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int y0, int y1, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r0_res01_band_v2(W, &v2, y0, y1, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r0_down11_full(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r0_down11_full_v2(W, &v2, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r1_head_band(
    const void* x2_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int y0, int y1, int y_in_base, int x2_preact, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r1_head_band_v2(x2_band, W, &v2, y0, y1, y_in_base, x2_preact, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r1_enc_rest(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r1_enc_rest_v2(W, &v2, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r0_dec04_band(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int y0, int y1, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r0_dec04_band_v2(W, &v2, y0, y1, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r0_dec05_band(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int y0, int y1, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r0_dec05_band_v2(W, &v2, y0, y1, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r0_dec_full(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r0_dec_full_v2(W, &v2, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r0_tail_pre_band(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int tf_lo, int tf_hi, void* out_ptr, int out_y_base, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r0_tail_pre_band_v2(W, &v2, tf_lo, tf_hi, out_ptr, out_y_base, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r0_head0_band(
    const void* x0_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int y0, int y1, int y_in_base, int x0_preact, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r0_head0_band_v2(x0_band, W, &v2, y0, y1, y_in_base, x0_preact, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r0_head1_band(
    const void* x1_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int y0, int y1, int y_in_base, int x1_preact, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r0_head1_band_v2(x1_band, W, &v2, y0, y1, y_in_base, x1_preact, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r0_head_only_band(
    const void* x0_band, const void* x1_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int y0, int y1, int y_in_base, int x0_preact, int x1_preact, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r0_head_only_band_v2(x0_band, x1_band, W, &v2, y0, y1, y_in_base, x0_preact, x1_preact, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r0_post_head_full(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r0_post_head_full_v2(W, &v2, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r0_post_x00_full(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r0_post_x00_full_v2(W, &v2, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r1_head_only_band(
    const void* x2_band,
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int y0, int y1, int y_in_base, int x2_preact, int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r1_head_only_band_v2(x2_band, W, &v2, y0, y1, y_in_base, x2_preact, flags, stream_ptr);
}

__declspec(dllexport) int gridnet_l2_r1_post_head_full(
    const gnet::GridNetWeights* W, const gnet::GridNetWorkspace* WS,
    int flags, void* stream_ptr) {
    if (!WS) return (int)cudaErrorInvalidValue;
    gnet::GridNetWorkspaceV2 v2 = gnet::make_legacy_ws_v2(WS);
    return gridnet_l2_r1_post_head_full_v2(W, &v2, flags, stream_ptr);
}

}  // extern "C"
