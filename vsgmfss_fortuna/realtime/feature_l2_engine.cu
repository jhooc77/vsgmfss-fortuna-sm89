// Custom SM89 6-Conv 4-Band L2-Resident FeatureNet Engine (Phase B S3B, Production V7)
// - 100% lossless FP16->FP32 HMMA (mma.sync.aligned.m16n8k16) across all 6 convolutions:
//   * Conv 1 (block1.1 + fused block1.2 LeakyReLU): phase16 2x2 double-buffered A pipelined kernel
//   * Conv 2/4/6 (block1.3/2.3/3.3 3x3 s=1): 2D spatial-patch SMEM + XOR-swizzled BK=64 HMMA
//     with precomputed A-row/x-tap addresses, L2-streaming cp.async.cg, 2 CTAs/SM (~115-120 TF)
//   * Conv 3 (block2.1 3x3 s=2 + fused prologue block2.0 & epilogue block2.2 LeakyReLU):
//     BK=64 2-stage XOR-hoisted IGEMM (2 CTAs/SM)
//   * Conv 5 (block3.1 3x3 s=2 + fused prologue block3.0 & epilogue block3.2 LeakyReLU):
//     BK=32 3-stage N=96 12-warp/SM XOR-hoisted IGEMM (2 CTAs/SM)
// - 4-Band L2-Resident Schedule (mode=4):
//   * Bands b=0..3 run Conv 1 -> Conv 2 -> Conv 3 on 136-row strips (16.17 MiB scratch_a1 +
//     16.0 MiB level1 band -> 32.2 MiB active working set << 48 MB L2!), zero halo recompute
//     on Conv 2/3, zero cudaMemcpyAsync, followed by full-frame Conv 4 -> Conv 5 -> Conv 6
//     with scratch_a3 aliased onto dead scratch_a1 (48.05 MiB total workspace).
// - Zero sm75_xmma, zero standalone PWN LeakyReLU, 0B register spill (0 LDL / 0 STL),
//   0.0 bitwise band-seam diff, 100% CUDA-graph compatible.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

namespace {

// -----------------------------------------------------------------------------
// Low-level SM80/SM89 PTX Primitives
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    int src_size = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
    );
}

__device__ __forceinline__ void cp_async_ca_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    int src_size = pred ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t leaky_relu_h2(uint32_t x, __half2 slope_h2) {
    __half2 h = *reinterpret_cast<__half2*>(&x);
    __half2 z = __float2half2_rn(0.0f);
    __half2 y = __hfma2(__hmin2(h, z), slope_h2, __hmax2(h, z));
    return *reinterpret_cast<uint32_t*>(&y);
}

__device__ __forceinline__ uint32_t leaky_relu_h2_unit(uint32_t x, __half2 slope_h2) {
    __half2 h = *reinterpret_cast<__half2*>(&x);
    __half2 y = __hmax2(h, __hmul2(h, slope_h2));
    return *reinterpret_cast<uint32_t*>(&y);
}

// -----------------------------------------------------------------------------
// Kernel 1: Conv 1 (block1.1 + fused block1.2 LeakyReLU) — Double-Buffered A
// -----------------------------------------------------------------------------

template <int TILES_X>
__global__ __launch_bounds__(128, 2)
void conv1_phase16_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ w_in,
    const float* __restrict__ bias,
    __half* __restrict__ out,
    int y_out_lo,
    int y_out_hi,
    int y_out_base,
    float slope_out
) {
    constexpr int H_FULL = 544;
    constexpr int W_FULL = 960;
    constexpr int TH = 4;
    constexpr int TW = 32;
    constexpr int PW = 36;
    constexpr int BN = 64;
    constexpr int A_STAGE_HALFS = 5 * PW * 16;
    constexpr int OUT_STRIDE = BN + 8;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half* smem_B = reinterpret_cast<__half*>(smem_raw);
    __half* smem_A = reinterpret_cast<__half*>(smem_raw + 8192);
    __half* smem_out = reinterpret_cast<__half*>(smem_raw + 8192 + 2 * A_STAGE_HALFS * 2);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int oy_tile = y_out_lo + blockIdx.y * TH;
    if (oy_tile >= y_out_hi) return;
    const int ox_tile_base = blockIdx.x * (TW * TILES_X);

    // Load entire 8 KB Conv1 weight into smem_B once per CTA (bypass 28 KB L1 -> direct L2->SMEM)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 128;
        int row = idx >> 3;
        int c = idx & 7;
        int phys_c = c ^ (row & 7);
        cp_async_cg_16(smem_u32(smem_B + (row * 8 + phys_c) * 8), w_in + idx * 8, true);
    }

    int p_iy[3], p_px[3], p_c[3], p_smem[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int idx = tid + i * 128;
        if (idx < 330) {
            int pix = idx >> 1;
            int c = idx & 1;
            int py = pix / 33;
            int px = pix - py * 33;
            p_iy[i] = oy_tile + py - 1;
            p_px[i] = px;
            p_c[i] = c;
            int phys_c = c ^ ((px >> 2) & 1);
            p_smem[i] = ((py * PW + px) * 2 + phys_c) * 8;
        } else {
            p_iy[i] = -2;
            p_px[i] = 0;
            p_c[i] = 0;
            p_smem[i] = 0;
        }
    }

    auto load_A_tile = [&](int stage, int ox_tile) {
        __half* dst = smem_A + stage * A_STAGE_HALFS;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int iy = p_iy[i];
            if (iy >= -1) {
                int ix = ox_tile + p_px[i] - 1;
                bool valid = (iy >= 0 && iy < H_FULL && ix >= 0 && ix < W_FULL);
                const __half* src = valid ? (x_in + ((iy * W_FULL + ix) * 16 + p_c[i] * 8)) : x_in;
                cp_async_cg_16(smem_u32(dst + p_smem[i]), src, valid);
            }
        }
    };

    load_A_tile(0, ox_tile_base);
    cp_async_commit();

    const int tid4 = lane_id & 3;
    const int group_id = lane_id >> 2;
    float b_reg[4][2];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col = warp_n * 32 + ni * 8 + tid4 * 2;
        b_reg[ni][0] = bias[col];
        b_reg[ni][1] = bias[col + 1];
    }

    uint32_t b_addr0[2];
    #pragma unroll
    for (int np = 0; np < 2; ++np) {
        int row_b = warp_n * 32 + np * 16 + ((lane_id >> 4) * 8) + (lane_id & 7);
        int log_c = (lane_id >> 3) & 1;
        int phys_c = log_c ^ (row_b & 7);
        b_addr0[np] = smem_u32(smem_B + (row_b * 8 + phys_c) * 8);
    }

    #pragma unroll 1
    for (int tx_rep = 0; tx_rep < TILES_X; ++tx_rep) {
        const int ox_tile = ox_tile_base + tx_rep * TW;
        if (ox_tile >= W_FULL) break;

        cp_async_wait<0>();
        __syncthreads();

        const int cur = tx_rep & 1;
        const int nxt = cur ^ 1;
        if (tx_rep + 1 < TILES_X && (ox_tile + TW) < W_FULL) {
            load_A_tile(nxt, ox_tile + TW);
            cp_async_commit();
        }

        const __half* cur_A = smem_A + cur * A_STAGE_HALFS;

        float acc[4][4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            const int py_off = tap >> 1;
            const int px_off = tap & 1;
            const uint32_t b_xor = static_cast<uint32_t>(tap * 32);

            uint32_t b_frag[4][2];
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldmatrix_x4(
                    b_frag[np * 2 + 0][0], b_frag[np * 2 + 0][1],
                    b_frag[np * 2 + 1][0], b_frag[np * 2 + 1][1],
                    b_addr0[np] ^ b_xor
                );
            }

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int m_base = warp_m * 64 + mi * 16;
                int ty = m_base >> 5;
                int tx_b = m_base & 16;
                int py = ty + py_off;
                int px = tx_b + (lane_id & 15) + px_off;
                int log_c = lane_id >> 4;
                int phys_c = log_c ^ ((px >> 2) & 1);
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(cur_A + ((py * PW + px) * 2 + phys_c) * 8));

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k16_f32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0, a1, a2, a3, b_frag[ni][0], b_frag[ni][1]
                    );
                }
            }
        }

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int m0 = warp_m * 64 + mi * 16 + group_id;
            int m1 = m0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int col = warp_n * 32 + ni * 8 + tid4 * 2;
                float v0 = acc[mi][ni][0] + b_reg[ni][0];
                float v1 = acc[mi][ni][1] + b_reg[ni][1];
                float v2 = acc[mi][ni][2] + b_reg[ni][0];
                float v3 = acc[mi][ni][3] + b_reg[ni][1];
                v0 = (v0 >= 0.0f) ? v0 : (v0 * slope_out);
                v1 = (v1 >= 0.0f) ? v1 : (v1 * slope_out);
                v2 = (v2 >= 0.0f) ? v2 : (v2 * slope_out);
                v3 = (v3 >= 0.0f) ? v3 : (v3 * slope_out);
                *reinterpret_cast<__half2*>(smem_out + m0 * OUT_STRIDE + col) =
                    __float22half2_rn(make_float2(v0, v1));
                *reinterpret_cast<__half2*>(smem_out + m1 * OUT_STRIDE + col) =
                    __float22half2_rn(make_float2(v2, v3));
            }
        }

        __syncthreads();

        const int col_c = (tid & 7) * 8;
        const int m_start = tid >> 3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int m = m_start + i * 16;
            int ty = m >> 5;
            int tx = m & 31;
            int oy = oy_tile + ty;
            if (oy < y_out_hi) {
                int ox = ox_tile + tx;
                uint4 val = *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + col_c);
                *reinterpret_cast<uint4*>(out + ((oy - y_out_base) * W_FULL + ox) * BN + col_c) = val;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Pure IGEMM BK=64 Spatial-Patch SMEM 3x3 Stride-1 Conv (Conv 2/4/6)
// - 2D spatial patch (10x18x64 = 22.5 KB) loaded once per ci_blk (reused 9x!)
// - Precomputed a_x_off[3] (zero XOR/shift/mask in tap loop) + L1-cached B (cp.async.ca)
// - XOR-immediate ldmatrix_x4 + double-buffered b_frag + 2 CTAs/SM (~115-120 TF)
// -----------------------------------------------------------------------------

template <int TH, int TW, int LOG2_TW, int BN, int WARPS_M, int WARPS_N, int STAGES_B, int MIN_BLOCKS>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLOCKS)
void conv3x3_s1_bk64_hybrid_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ w_in,
    const float* __restrict__ bias,
    __half* __restrict__ out,
    int W_DIM,
    int Ci,
    int Co,
    int y_out_lo,
    int y_out_hi,
    int y_out_base,
    int y_in_base,
    int y_in_valid_lo,
    int y_in_valid_hi
) {
    static_assert(TW == 16, "TW==16 required for fast precomputed a_x_off[3]");
    constexpr int BM = TH * TW;
    constexpr int BK = 64;
    constexpr int PH = TH + 2;
    constexpr int PW = TW + 2;
    constexpr int PATCH_PIX = PH * PW;
    constexpr int PATCH_CHUNKS = PATCH_PIX * 8;
    constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int WM_TILES = WM / 16;
    constexpr int WN_TILES = WN / 8;
    constexpr int A_HALFS = PATCH_PIX * BK;
    constexpr int B_STAGE_HALFS = BN * BK;
    constexpr int B_STAGE_BYTES = B_STAGE_HALFS * 2;
    constexpr int B_CHUNKS = BN * 8;
    constexpr int OUT_STRIDE = BN + 8;
    constexpr uint32_t A_ROW_BYTES = static_cast<uint32_t>(PW * BK * 2); // 2,304 B (128B aligned!)

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half* smem_A = reinterpret_cast<__half*>(smem_raw);
    __half* smem_B = smem_A + A_HALFS;
    __half* smem_out = smem_A;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    const int n_base = blockIdx.x * BN;
    const int ox_tile = blockIdx.y * TW;
    const int oy_tile = y_out_lo + blockIdx.z * TH;
    if (oy_tile >= y_out_hi) return;

    const int n_ci = Ci >> 6;
    const uint32_t smem_A_base = smem_u32(smem_A);
    const uint32_t smem_B_base = smem_u32(smem_B);

    constexpr int MAX_A_ITERS = (PATCH_CHUNKS + NTHREADS - 1) / NTHREADS;
    int a_gmem_off[MAX_A_ITERS];
    uint32_t a_smem_addr[MAX_A_ITERS];
    uint8_t a_valid[MAX_A_ITERS];
    #pragma unroll
    for (int it = 0; it < MAX_A_ITERS; ++it) {
        int idx = tid + it * NTHREADS;
        if (idx < PATCH_CHUNKS) {
            int pix = idx >> 3;
            int c = idx & 7;
            int py = pix / PW;
            int px = pix - py * PW;
            int iy = oy_tile + py - 1;
            int ix = ox_tile + px - 1;
            bool ok = (iy >= y_in_valid_lo && iy < y_in_valid_hi && ix >= 0 && ix < W_DIM);
            a_valid[it] = ok ? 1 : 0;
            a_gmem_off[it] = ok ? (((iy - y_in_base) * W_DIM + ix) * Ci + c * 8) : 0;
            int phys_c = c ^ (px & 7);
            a_smem_addr[it] = smem_A_base + static_cast<uint32_t>((pix * 8 + phys_c) * 16);
        } else {
            a_valid[it] = 2;
            a_gmem_off[it] = 0;
            a_smem_addr[it] = 0;
        }
    }

    constexpr int B_ITERS = B_CHUNKS / NTHREADS;
    uint32_t b_smem_off[B_ITERS];
    #pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        int idx = tid + it * NTHREADS;
        int row = idx >> 3;
        int c = idx & 7;
        int phys_c = c ^ (row & 7);
        b_smem_off[it] = static_cast<uint32_t>((row * 8 + phys_c) * 16);
    }

    auto load_B_tile = [&](int stage, int g_step) {
        uint32_t base_addr = smem_B_base + static_cast<uint32_t>(stage * B_STAGE_BYTES);
        const __half* w_step = w_in + (static_cast<size_t>(g_step) * Co + n_base) * BK;
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            int idx = tid + it * NTHREADS;
            cp_async_cg_16(base_addr + b_smem_off[it], w_step + idx * 8, true);
        }
    };

    float acc[WM_TILES][WN_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi)
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    uint32_t b_off0[WN_TILES / 2];
    {
        const int b_row_local = warp_n * WN + ((lane_id >> 4) * 8) + (lane_id & 7);
        const int b_c_off = (lane_id >> 3) & 1;
        #pragma unroll
        for (int np = 0; np < WN_TILES / 2; ++np) {
            int rb = b_row_local + np * 16;
            int phys_c = b_c_off ^ (rb & 7);
            b_off0[np] = static_cast<uint32_t>((rb * 8 + phys_c) * 16);
        }
    }

    // Precompute A x-offset for kx = 0, 1, 2 in 3 scalar regs (zero local-mem array, 0B stack!)
    const int a_lane_x = lane_id & 15;
    const int a_c_off = lane_id >> 4;
    const uint32_t a_warp_y_base = smem_A_base + static_cast<uint32_t>((warp_m * (WM >> LOG2_TW)) * A_ROW_BYTES);
    auto make_ax_off = [&](int kx) -> uint32_t {
        int px = a_lane_x + kx;
        int phys_c = a_c_off ^ (px & 7);
        return static_cast<uint32_t>((px * 8 + phys_c) * 16);
    };
    const uint32_t a_x0 = make_ax_off(0);
    const uint32_t a_x1 = make_ax_off(1);
    const uint32_t a_x2 = make_ax_off(2);

    for (int ci_blk = 0; ci_blk < n_ci; ++ci_blk) {
        if (ci_blk > 0) {
            __syncthreads();
        }

        const __half* x_ci = x_in + ci_blk * BK;
        #pragma unroll
        for (int it = 0; it < MAX_A_ITERS; ++it) {
            if (a_valid[it] != 2) {
                bool ok = (a_valid[it] != 0);
                cp_async_cg_16(a_smem_addr[it], ok ? (x_ci + a_gmem_off[it]) : x_in, ok);
            }
        }
        load_B_tile(0, ci_blk * 9 + 0);
        cp_async_commit();

        if constexpr (STAGES_B >= 3) {
            load_B_tile(1, ci_blk * 9 + 1);
            cp_async_commit();
        }

        int b_stage = 0;
        int ky = 0, kx = 0;
        #pragma unroll 1
        for (int tap = 0; tap < 9; ++tap) {
            if constexpr (STAGES_B >= 3) {
                if (tap < 8) {
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            if constexpr (STAGES_B >= 3) {
                if (tap + 2 < 9) {
                    int nxt = b_stage + 2;
                    if (nxt >= 3) nxt -= 3;
                    load_B_tile(nxt, ci_blk * 9 + tap + 2);
                    cp_async_commit();
                }
            } else {
                if (tap + 1 < 9) {
                    load_B_tile(b_stage ^ 1, ci_blk * 9 + tap + 1);
                    cp_async_commit();
                }
            }

            const uint32_t cur_B_base = smem_B_base + static_cast<uint32_t>(b_stage * B_STAGE_BYTES);
            const uint32_t ax_cur = (kx == 0) ? a_x0 : ((kx == 1) ? a_x1 : a_x2);
            const uint32_t a_tap_base = a_warp_y_base + static_cast<uint32_t>(ky) * A_ROW_BYTES + ax_cur;

            uint32_t b_frag[2][WN_TILES][2];
            #pragma unroll
            for (int np = 0; np < WN_TILES / 2; ++np) {
                ldmatrix_x4(
                    b_frag[0][np * 2 + 0][0], b_frag[0][np * 2 + 0][1],
                    b_frag[0][np * 2 + 1][0], b_frag[0][np * 2 + 1][1],
                    cur_B_base + b_off0[np]
                );
            }

            #pragma unroll
            for (int k_sub = 0; k_sub < 4; ++k_sub) {
                const int cur = k_sub & 1;
                const int nxt = cur ^ 1;
                if (k_sub < 3) {
                    const uint32_t b_xor = static_cast<uint32_t>((k_sub + 1) * 32);
                    #pragma unroll
                    for (int np = 0; np < WN_TILES / 2; ++np) {
                        ldmatrix_x4(
                            b_frag[nxt][np * 2 + 0][0], b_frag[nxt][np * 2 + 0][1],
                            b_frag[nxt][np * 2 + 1][0], b_frag[nxt][np * 2 + 1][1],
                            (cur_B_base + b_off0[np]) ^ b_xor
                        );
                    }
                }

                const uint32_t a_xor = static_cast<uint32_t>(k_sub * 32);
                const uint32_t a_k_base = a_tap_base ^ a_xor;
                #pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, a_k_base + static_cast<uint32_t>(mi) * A_ROW_BYTES);
                    #pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni) {
                        mma_m16n8k16_f32(
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                            a0, a1, a2, a3, b_frag[cur][ni][0], b_frag[cur][ni][1]
                        );
                    }
                }
            }

            if constexpr (STAGES_B >= 3) {
                if (++b_stage == 3) b_stage = 0;
            } else {
                b_stage ^= 1;
            }
            if (++kx == 3) { kx = 0; ++ky; }
        }
    }

    __syncthreads();

    const int group_id = lane_id >> 2;
    const int tid4 = lane_id & 3;
    #pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        int col = warp_n * WN + ni * 8 + tid4 * 2;
        float b0 = bias[n_base + col];
        float b1 = bias[n_base + col + 1];
        #pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            int m0 = warp_m * WM + mi * 16 + group_id;
            int m1 = m0 + 8;
            *reinterpret_cast<__half2*>(smem_out + m0 * OUT_STRIDE + col) =
                __float22half2_rn(make_float2(acc[mi][ni][0] + b0, acc[mi][ni][1] + b1));
            *reinterpret_cast<__half2*>(smem_out + m1 * OUT_STRIDE + col) =
                __float22half2_rn(make_float2(acc[mi][ni][2] + b0, acc[mi][ni][3] + b1));
        }
    }

    __syncthreads();

    constexpr int CHUNKS_PER_ROW = BN / 8;
    constexpr int TOTAL_OUT_CHUNKS = BM * CHUNKS_PER_ROW;
    #pragma unroll
    for (int idx = tid; idx < TOTAL_OUT_CHUNKS; idx += NTHREADS) {
        int m = idx / CHUNKS_PER_ROW;
        int c_off = (idx % CHUNKS_PER_ROW) * 8;
        int ty = m >> LOG2_TW;
        int tx = m & (TW - 1);
        int oy = oy_tile + ty;
        if (oy < y_out_hi) {
            int ox = ox_tile + tx;
            uint4 val = *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + c_off);
            *reinterpret_cast<uint4*>(out + ((oy - y_out_base) * W_DIM + ox) * Co + n_base + c_off) = val;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 3A: BK=64 Stride-2 IGEMM (Conv 3 winner, fused prologue+epilogue LeakyReLU)
// -----------------------------------------------------------------------------

template <int TH, int TW, int LOG2_TW, int BN, int WARPS_M, int WARPS_N, int STAGES, int MIN_BLOCKS, bool PROLOGUE_UNIT_SLOPE>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLOCKS)
void conv3x3_s2_igemm_bk64_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ w_in,
    const float* __restrict__ bias,
    __half* __restrict__ out,
    int H_in,
    int W_in,
    int W_out,
    int Ci,
    int Co,
    int y_out_lo,
    int y_out_hi,
    int y_out_base,
    float slope_in,
    float slope_out
) {
    constexpr int BM = TH * TW;
    constexpr int BK = 64;
    constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int WM_TILES = WM / 16;
    constexpr int WN_TILES = WN / 8;
    constexpr int A_STAGE_HALFS = BM * BK;
    constexpr int B_STAGE_HALFS = BN * BK;
    constexpr int A_STAGE_BYTES = A_STAGE_HALFS * 2;
    constexpr int B_STAGE_BYTES = B_STAGE_HALFS * 2;
    constexpr int A_CHUNKS = BM * 8;
    constexpr int B_CHUNKS = BN * 8;
    constexpr int OUT_STRIDE = BN + 8;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half* smem_A = reinterpret_cast<__half*>(smem_raw);
    __half* smem_B = smem_A + STAGES * A_STAGE_HALFS;
    __half* smem_out = smem_A;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    const int n_base = blockIdx.x * BN;
    const int ox_tile = blockIdx.y * TW;
    const int oy_tile = y_out_lo + blockIdx.z * TH;
    if (oy_tile >= y_out_hi) return;

    const int n_ci = Ci >> 6;
    const int total_steps = n_ci * 9;
    const __half2 slope_in_h2 = __float2half2_rn(slope_in);
    const uint32_t smem_A_base = smem_u32(smem_A);
    const uint32_t smem_B_base = smem_u32(smem_B);

    constexpr int A_ITERS = (A_CHUNKS + NTHREADS - 1) / NTHREADS;
    constexpr int PIX_PER_PASS = NTHREADS >> 3;
    const int a_c = tid & 7;
    const int a_m0 = tid >> 3;
    const int a_tx = a_m0 & (TW - 1);
    const int a_ty0 = a_m0 >> LOG2_TW;
    const int a_ox2 = 2 * (ox_tile + a_tx) - 1;

    uint32_t a_smem_off[A_ITERS];
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        int m = a_m0 + it * PIX_PER_PASS;
        int phys_c = a_c ^ (m & 7);
        a_smem_off[it] = static_cast<uint32_t>((m * 8 + phys_c) * 16);
    }

    constexpr int B_ITERS = B_CHUNKS / NTHREADS;
    uint32_t b_smem_off[B_ITERS];
    #pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        int idx = tid + it * NTHREADS;
        int row = idx >> 3;
        int c = idx & 7;
        int phys_c = c ^ (row & 7);
        b_smem_off[it] = static_cast<uint32_t>((row * 8 + phys_c) * 16);
    }

    auto load_AB_stage = [&](int stage, int ci_blk, int tap, int ky, int kx) {
        const int c_off = ci_blk * BK + a_c * 8;
        const int ix = a_ox2 + kx;
        const bool x_ok = (ix >= 0 && ix < W_in);

        const uint32_t dst_A_base = smem_A_base + static_cast<uint32_t>(stage * A_STAGE_BYTES);
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            int m = a_m0 + it * PIX_PER_PASS;
            if (m < BM) {
                int ix_cur = ((PIX_PER_PASS & (TW - 1)) == 0) ? ix : (2 * (ox_tile + (m & (TW - 1))) + kx - 1);
                bool x_cur_ok = ((PIX_PER_PASS & (TW - 1)) == 0) ? x_ok : (ix_cur >= 0 && ix_cur < W_in);
                int ty_cur = ((PIX_PER_PASS & (TW - 1)) == 0) ? (a_ty0 + ((it * PIX_PER_PASS) >> LOG2_TW)) : (m >> LOG2_TW);
                int oy = oy_tile + ty_cur;
                int iy = 2 * oy + ky - 1;
                bool valid = (oy < y_out_hi) && x_cur_ok && (iy >= 0 && iy < H_in);
                const __half* src = valid ? (x_in + (iy * W_in + ix_cur) * Ci + c_off) : x_in;
                cp_async_ca_16(dst_A_base + a_smem_off[it], src, valid);
            }
        }

        const uint32_t dst_B_base = smem_B_base + static_cast<uint32_t>(stage * B_STAGE_BYTES);
        const int g_step = ci_blk * 9 + tap;
        const __half* w_step = w_in + (static_cast<size_t>(g_step) * Co + n_base) * BK;
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            int idx = tid + it * NTHREADS;
            cp_async_cg_16(dst_B_base + b_smem_off[it], w_step + idx * 8, true);
        }
    };

    load_AB_stage(0, 0, 0, 0, 0);
    cp_async_commit();

    float acc[WM_TILES][WN_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi)
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    uint32_t b_off0[WN_TILES / 2];
    {
        const int b_row_local = warp_n * WN + ((lane_id >> 4) * 8) + (lane_id & 7);
        const int b_c_off = (lane_id >> 3) & 1;
        #pragma unroll
        for (int np = 0; np < WN_TILES / 2; ++np) {
            int rb = b_row_local + np * 16;
            int phys_c = b_c_off ^ (rb & 7);
            b_off0[np] = static_cast<uint32_t>((rb * 8 + phys_c) * 16);
        }
    }
    uint32_t a_off0[WM_TILES];
    {
        const int a_row_local = warp_m * WM + (lane_id & 15);
        const int a_c_off = lane_id >> 4;
        #pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            int ra = a_row_local + mi * 16;
            int phys_c = a_c_off ^ (ra & 7);
            a_off0[mi] = static_cast<uint32_t>((ra * 8 + phys_c) * 16);
        }
    }

    int p_ci = 0, p_tap = 1, p_ky = 0, p_kx = 1;
    int stage = 0;
    for (int g = 0; g < total_steps; ++g) {
        cp_async_wait<0>();
        __syncthreads();

        if (g + 1 < total_steps) {
            load_AB_stage(stage ^ 1, p_ci, p_tap, p_ky, p_kx);
            cp_async_commit();
            if (++p_kx == 3) { p_kx = 0; ++p_ky; }
            if (++p_tap == 9) { p_tap = 0; p_ky = 0; p_kx = 0; ++p_ci; }
        }

        const uint32_t cur_A_base = smem_A_base + static_cast<uint32_t>(stage * A_STAGE_BYTES);
        const uint32_t cur_B_base = smem_B_base + static_cast<uint32_t>(stage * B_STAGE_BYTES);

        uint32_t b_frag[2][WN_TILES][2];
        #pragma unroll
        for (int np = 0; np < WN_TILES / 2; ++np) {
            ldmatrix_x4(
                b_frag[0][np * 2 + 0][0], b_frag[0][np * 2 + 0][1],
                b_frag[0][np * 2 + 1][0], b_frag[0][np * 2 + 1][1],
                cur_B_base + b_off0[np]
            );
        }

        #pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            const int cur = k_sub & 1;
            const int nxt = cur ^ 1;
            if (k_sub < 3) {
                const uint32_t b_xor = static_cast<uint32_t>((k_sub + 1) * 32);
                #pragma unroll
                for (int np = 0; np < WN_TILES / 2; ++np) {
                    ldmatrix_x4(
                        b_frag[nxt][np * 2 + 0][0], b_frag[nxt][np * 2 + 0][1],
                        b_frag[nxt][np * 2 + 1][0], b_frag[nxt][np * 2 + 1][1],
                        (cur_B_base + b_off0[np]) ^ b_xor
                    );
                }
            }

            const uint32_t a_xor = static_cast<uint32_t>(k_sub * 32);
            #pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, (cur_A_base + a_off0[mi]) ^ a_xor);

                if constexpr (PROLOGUE_UNIT_SLOPE) {
                    a0 = leaky_relu_h2_unit(a0, slope_in_h2);
                    a1 = leaky_relu_h2_unit(a1, slope_in_h2);
                    a2 = leaky_relu_h2_unit(a2, slope_in_h2);
                    a3 = leaky_relu_h2_unit(a3, slope_in_h2);
                } else {
                    a0 = leaky_relu_h2(a0, slope_in_h2);
                    a1 = leaky_relu_h2(a1, slope_in_h2);
                    a2 = leaky_relu_h2(a2, slope_in_h2);
                    a3 = leaky_relu_h2(a3, slope_in_h2);
                }

                #pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    mma_m16n8k16_f32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0, a1, a2, a3, b_frag[cur][ni][0], b_frag[cur][ni][1]
                    );
                }
            }
        }

        stage ^= 1;
    }

    __syncthreads();

    const int group_id = lane_id >> 2;
    const int tid4 = lane_id & 3;
    #pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        int col = warp_n * WN + ni * 8 + tid4 * 2;
        float b0 = bias[n_base + col];
        float b1 = bias[n_base + col + 1];
        #pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            int m0 = warp_m * WM + mi * 16 + group_id;
            int m1 = m0 + 8;
            float v0 = acc[mi][ni][0] + b0;
            float v1 = acc[mi][ni][1] + b1;
            float v2 = acc[mi][ni][2] + b0;
            float v3 = acc[mi][ni][3] + b1;
            v0 = (v0 >= 0.0f) ? v0 : (v0 * slope_out);
            v1 = (v1 >= 0.0f) ? v1 : (v1 * slope_out);
            v2 = (v2 >= 0.0f) ? v2 : (v2 * slope_out);
            v3 = (v3 >= 0.0f) ? v3 : (v3 * slope_out);
            *reinterpret_cast<__half2*>(smem_out + m0 * OUT_STRIDE + col) =
                __float22half2_rn(make_float2(v0, v1));
            *reinterpret_cast<__half2*>(smem_out + m1 * OUT_STRIDE + col) =
                __float22half2_rn(make_float2(v2, v3));
        }
    }

    __syncthreads();

    constexpr int CHUNKS_PER_ROW = BN / 8;
    constexpr int TOTAL_OUT_CHUNKS = BM * CHUNKS_PER_ROW;
    #pragma unroll
    for (int idx = tid; idx < TOTAL_OUT_CHUNKS; idx += NTHREADS) {
        int m = idx / CHUNKS_PER_ROW;
        int c_off = (idx % CHUNKS_PER_ROW) * 8;
        int ty = m >> LOG2_TW;
        int tx = m & (TW - 1);
        int oy = oy_tile + ty;
        if (oy < y_out_hi) {
            int ox = ox_tile + tx;
            uint4 val = *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + c_off);
            *reinterpret_cast<uint4*>(out + ((oy - y_out_base) * W_out + ox) * Co + n_base + c_off) = val;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 3B: BK=32 3-Stage Stride-2 IGEMM (Conv 5 N=96 12-warp/SM winner!)
// -----------------------------------------------------------------------------

template <int TH, int TW, int LOG2_TW, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS, bool PROLOGUE_UNIT_SLOPE>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLOCKS)
void conv3x3_s2_igemm_bk32_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ w_in,
    const float* __restrict__ bias,
    __half* __restrict__ out,
    int H_in,
    int W_in,
    int W_out,
    int Ci,
    int Co,
    int y_out_lo,
    int y_out_hi,
    int y_out_base,
    float slope_in,
    float slope_out
) {
    constexpr int BM = TH * TW;
    constexpr int BK = 32;
    constexpr int STAGES = 3;
    constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int WM_TILES = WM / 16;
    constexpr int WN_TILES = WN / 8;
    constexpr int A_STAGE_HALFS = BM * BK;
    constexpr int B_STAGE_HALFS = BN * BK;
    constexpr int A_STAGE_BYTES = A_STAGE_HALFS * 2;
    constexpr int B_STAGE_BYTES = B_STAGE_HALFS * 2;
    constexpr int A_CHUNKS = BM * 4;
    constexpr int B_CHUNKS = BN * 4;
    constexpr int OUT_STRIDE = BN + 8;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half* smem_A = reinterpret_cast<__half*>(smem_raw);
    __half* smem_B = smem_A + STAGES * A_STAGE_HALFS;
    __half* smem_out = smem_A;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    const int n_base = blockIdx.x * BN;
    const int ox_tile = blockIdx.y * TW;
    const int oy_tile = y_out_lo + blockIdx.z * TH;
    if (oy_tile >= y_out_hi) return;

    const int n_ci32 = Ci >> 5;
    const int total_steps = n_ci32 * 9;
    const __half2 slope_in_h2 = __float2half2_rn(slope_in);
    const uint32_t smem_A_base = smem_u32(smem_A);
    const uint32_t smem_B_base = smem_u32(smem_B);

    constexpr int A_ITERS = (A_CHUNKS + NTHREADS - 1) / NTHREADS;
    constexpr int PIX_PER_PASS = NTHREADS >> 2;
    const int a_c = tid & 3;
    const int a_m0 = tid >> 2;
    const int a_tx = a_m0 & (TW - 1);
    const int a_ty0 = a_m0 >> LOG2_TW;
    const int a_ox2 = 2 * (ox_tile + a_tx) - 1;

    uint32_t a_smem_off[A_ITERS];
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        int m = a_m0 + it * PIX_PER_PASS;
        int phys_c = a_c ^ ((m >> 1) & 3);
        a_smem_off[it] = static_cast<uint32_t>((m * 4 + phys_c) * 16);
    }

    constexpr int B_ITERS = B_CHUNKS / NTHREADS;
    uint32_t b_smem_off[B_ITERS];
    int b_gmem_off[B_ITERS];
    #pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        int idx = tid + it * NTHREADS;
        int row = idx >> 2;
        int c = idx & 3;
        int phys_c = c ^ ((row >> 1) & 3);
        b_smem_off[it] = static_cast<uint32_t>((row * 4 + phys_c) * 16);
        b_gmem_off[it] = row * 64 + c * 8;
    }

    auto load_AB_stage = [&](int stage, int ci32, int tap, int ky, int kx) {
        const int c_off = ci32 * BK + a_c * 8;
        const int ix = a_ox2 + kx;
        const bool x_ok = (ix >= 0 && ix < W_in);

        const uint32_t dst_A_base = smem_A_base + static_cast<uint32_t>(stage * A_STAGE_BYTES);
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            int m = a_m0 + it * PIX_PER_PASS;
            if (m < BM) {
                int ix_cur = ((PIX_PER_PASS & (TW - 1)) == 0) ? ix : (2 * (ox_tile + (m & (TW - 1))) + kx - 1);
                bool x_cur_ok = ((PIX_PER_PASS & (TW - 1)) == 0) ? x_ok : (ix_cur >= 0 && ix_cur < W_in);
                int ty_cur = ((PIX_PER_PASS & (TW - 1)) == 0) ? (a_ty0 + ((it * PIX_PER_PASS) >> LOG2_TW)) : (m >> LOG2_TW);
                int oy = oy_tile + ty_cur;
                int iy = 2 * oy + ky - 1;
                bool valid = (oy < y_out_hi) && x_cur_ok && (iy >= 0 && iy < H_in);
                const __half* src = valid ? (x_in + (iy * W_in + ix_cur) * Ci + c_off) : x_in;
                cp_async_ca_16(dst_A_base + a_smem_off[it], src, valid);
            }
        }

        const uint32_t dst_B_base = smem_B_base + static_cast<uint32_t>(stage * B_STAGE_BYTES);
        const int c64 = ci32 >> 1;
        const int half32 = ci32 & 1;
        const __half* w_step = w_in + (static_cast<size_t>(c64 * 9 + tap) * Co + n_base) * 64 + half32 * 32;
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            cp_async_cg_16(dst_B_base + b_smem_off[it], w_step + b_gmem_off[it], true);
        }
    };

    load_AB_stage(0, 0, 0, 0, 0);
    cp_async_commit();
    load_AB_stage(1, 0, 1, 0, 1);
    cp_async_commit();

    float acc[WM_TILES][WN_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi)
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    uint32_t b_off0[WN_TILES / 2];
    {
        const int b_row_local = warp_n * WN + ((lane_id >> 4) * 8) + (lane_id & 7);
        const int b_c_off = (lane_id >> 3) & 1;
        #pragma unroll
        for (int np = 0; np < WN_TILES / 2; ++np) {
            int rb = b_row_local + np * 16;
            int phys_c = b_c_off ^ ((rb >> 1) & 3);
            b_off0[np] = static_cast<uint32_t>((rb * 4 + phys_c) * 16);
        }
    }
    uint32_t a_off0[WM_TILES];
    {
        const int a_row_local = warp_m * WM + (lane_id & 15);
        const int a_c_off = lane_id >> 4;
        #pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            int ra = a_row_local + mi * 16;
            int phys_c = a_c_off ^ ((ra >> 1) & 3);
            a_off0[mi] = static_cast<uint32_t>((ra * 4 + phys_c) * 16);
        }
    }

    int p_ci = 0, p_tap = 2, p_ky = 0, p_kx = 2;
    int stage = 0;

    for (int g = 0; g < total_steps; ++g) {
        if (g + 1 < total_steps) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (g + 2 < total_steps) {
            int nxt = stage + 2;
            if (nxt >= 3) nxt -= 3;
            load_AB_stage(nxt, p_ci, p_tap, p_ky, p_kx);
            cp_async_commit();
            if (++p_kx == 3) { p_kx = 0; ++p_ky; }
            if (++p_tap == 9) { p_tap = 0; p_ky = 0; p_kx = 0; ++p_ci; }
        }

        const uint32_t cur_A_base = smem_A_base + static_cast<uint32_t>(stage * A_STAGE_BYTES);
        const uint32_t cur_B_base = smem_B_base + static_cast<uint32_t>(stage * B_STAGE_BYTES);

        uint32_t b_frag[2][WN_TILES][2];
        #pragma unroll
        for (int np = 0; np < WN_TILES / 2; ++np) {
            ldmatrix_x4(
                b_frag[0][np * 2 + 0][0], b_frag[0][np * 2 + 0][1],
                b_frag[0][np * 2 + 1][0], b_frag[0][np * 2 + 1][1],
                cur_B_base + b_off0[np]
            );
        }

        #pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            if (k_sub == 0) {
                #pragma unroll
                for (int np = 0; np < WN_TILES / 2; ++np) {
                    ldmatrix_x4(
                        b_frag[1][np * 2 + 0][0], b_frag[1][np * 2 + 0][1],
                        b_frag[1][np * 2 + 1][0], b_frag[1][np * 2 + 1][1],
                        (cur_B_base + b_off0[np]) ^ 32u
                    );
                }
            }
            const uint32_t a_xor = static_cast<uint32_t>(k_sub * 32);
            #pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, (cur_A_base + a_off0[mi]) ^ a_xor);
                if constexpr (PROLOGUE_UNIT_SLOPE) {
                    a0 = leaky_relu_h2_unit(a0, slope_in_h2);
                    a1 = leaky_relu_h2_unit(a1, slope_in_h2);
                    a2 = leaky_relu_h2_unit(a2, slope_in_h2);
                    a3 = leaky_relu_h2_unit(a3, slope_in_h2);
                } else {
                    a0 = leaky_relu_h2(a0, slope_in_h2);
                    a1 = leaky_relu_h2(a1, slope_in_h2);
                    a2 = leaky_relu_h2(a2, slope_in_h2);
                    a3 = leaky_relu_h2(a3, slope_in_h2);
                }
                #pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    mma_m16n8k16_f32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0, a1, a2, a3, b_frag[k_sub][ni][0], b_frag[k_sub][ni][1]
                    );
                }
            }
        }

        if (++stage == 3) stage = 0;
    }

    __syncthreads();

    const int group_id = lane_id >> 2;
    const int tid4 = lane_id & 3;
    #pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        int col = warp_n * WN + ni * 8 + tid4 * 2;
        float b0 = bias[n_base + col];
        float b1 = bias[n_base + col + 1];
        #pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            int m0 = warp_m * WM + mi * 16 + group_id;
            int m1 = m0 + 8;
            float v0 = acc[mi][ni][0] + b0;
            float v1 = acc[mi][ni][1] + b1;
            float v2 = acc[mi][ni][2] + b0;
            float v3 = acc[mi][ni][3] + b1;
            v0 = (v0 >= 0.0f) ? v0 : (v0 * slope_out);
            v1 = (v1 >= 0.0f) ? v1 : (v1 * slope_out);
            v2 = (v2 >= 0.0f) ? v2 : (v2 * slope_out);
            v3 = (v3 >= 0.0f) ? v3 : (v3 * slope_out);
            *reinterpret_cast<__half2*>(smem_out + m0 * OUT_STRIDE + col) =
                __float22half2_rn(make_float2(v0, v1));
            *reinterpret_cast<__half2*>(smem_out + m1 * OUT_STRIDE + col) =
                __float22half2_rn(make_float2(v2, v3));
        }
    }

    __syncthreads();

    constexpr int CHUNKS_PER_ROW = BN / 8;
    constexpr int TOTAL_OUT_CHUNKS = BM * CHUNKS_PER_ROW;
    #pragma unroll
    for (int idx = tid; idx < TOTAL_OUT_CHUNKS; idx += NTHREADS) {
        int m = idx / CHUNKS_PER_ROW;
        int c_off = (idx % CHUNKS_PER_ROW) * 8;
        int ty = m >> LOG2_TW;
        int tx = m & (TW - 1);
        int oy = oy_tile + ty;
        if (oy < y_out_hi) {
            int ox = ox_tile + tx;
            uint4 val = *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + c_off);
            *reinterpret_cast<uint4*>(out + ((oy - y_out_base) * W_out + ox) * Co + n_base + c_off) = val;
        }
    }
}

// -----------------------------------------------------------------------------
// Launch Wrappers & SMEM Sizing
// -----------------------------------------------------------------------------

static constexpr size_t align256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

static constexpr size_t SMEM_C1_DB              = 8192 + 2 * 5 * 36 * 16 * 2 + 128 * 72 * 2; // 38,144 B (2 CTAs/SM)
static constexpr size_t SMEM_S1_8x16_N64_S3     = (10 * 18 * 64 + 3 * 64 * 64) * 2;          // 47,616 B (2 CTAs/SM)
static constexpr size_t SMEM_S1_8x16_N64_S2     = (10 * 18 * 64 + 2 * 64 * 64) * 2;          // 39,424 B (2 CTAs/SM)
static constexpr size_t SMEM_S2_BK64_64_128_S2  = 2 * (64 + 128) * 64 * 2;                   // 49,152 B (2 CTAs/SM)
static constexpr size_t SMEM_S2_BK64_128_64_S2  = 2 * (128 + 64) * 64 * 2;                   // 49,152 B (2 CTAs/SM)
static constexpr size_t SMEM_S2_BK32_128_96_S3  = 3 * (128 + 96) * 32 * 2;                   // 43,008 B (2 CTAs/SM)

inline int div_up(int a, int b) { return (a + b - 1) / b; }

static void launch_conv1(
    const __half* x, const __half* w, const float* b, __half* out,
    int y_lo, int y_hi, int y_base, float s1_2, int tile_flags, cudaStream_t stream
) {
    if (tile_flags & 1) {
        constexpr int TILES_X = 3;
        dim3 grid(960 / (32 * TILES_X), div_up(y_hi - y_lo, 4), 1);
        conv1_phase16_kernel<TILES_X><<<grid, 128, SMEM_C1_DB, stream>>>(
            x, w, b, out, y_lo, y_hi, y_base, s1_2
        );
    } else {
        constexpr int TILES_X = 2;
        dim3 grid(960 / (32 * TILES_X), div_up(y_hi - y_lo, 4), 1);
        conv1_phase16_kernel<TILES_X><<<grid, 128, SMEM_C1_DB, stream>>>(
            x, w, b, out, y_lo, y_hi, y_base, s1_2
        );
    }
}

static void launch_conv_s1(
    const __half* x, const __half* w, const float* b, __half* out,
    int W_DIM, int Ci, int Co,
    int y_lo, int y_hi, int y_in_base, int y_in_vlo, int y_in_vhi,
    bool use_s2, cudaStream_t stream
) {
    dim3 grid(Co / 64, W_DIM / 16, div_up(y_hi - y_lo, 8));
    if (use_s2) {
        conv3x3_s1_bk64_hybrid_kernel<8, 16, 4, 64, 2, 2, 2, 2><<<grid, 128, SMEM_S1_8x16_N64_S2, stream>>>(
            x, w, b, out, W_DIM, Ci, Co, y_lo, y_hi, 0, y_in_base, y_in_vlo, y_in_vhi
        );
    } else {
        conv3x3_s1_bk64_hybrid_kernel<8, 16, 4, 64, 2, 2, 3, 2><<<grid, 128, SMEM_S1_8x16_N64_S3, stream>>>(
            x, w, b, out, W_DIM, Ci, Co, y_lo, y_hi, 0, y_in_base, y_in_vlo, y_in_vhi
        );
    }
}

static void launch_conv3(
    const __half* x, const __half* w, const float* b, __half* out,
    int y_lo, int y_hi, int y_out_base, float s2_0, float s2_2, cudaStream_t stream
) {
    bool unit = (s2_0 >= 0.0f && s2_0 <= 1.0f);
    dim3 grid(1, 480 / 16, div_up(y_hi - y_lo, 4));
    if (unit) {
        conv3x3_s2_igemm_bk64_kernel<4, 16, 4, 128, 1, 4, 2, 2, true><<<grid, 128, SMEM_S2_BK64_64_128_S2, stream>>>(
            x, w, b, out, 544, 960, 480, 64, 128, y_lo, y_hi, y_out_base, s2_0, s2_2
        );
    } else {
        conv3x3_s2_igemm_bk64_kernel<4, 16, 4, 128, 1, 4, 2, 2, false><<<grid, 128, SMEM_S2_BK64_64_128_S2, stream>>>(
            x, w, b, out, 544, 960, 480, 64, 128, y_lo, y_hi, y_out_base, s2_0, s2_2
        );
    }
}

static void launch_conv5(
    const __half* x, const __half* w, const float* b, __half* out,
    int y_lo, int y_hi, int y_out_base, float s3_0, float s3_2,
    int tile_flags, cudaStream_t stream
) {
    bool unit = (s3_0 >= 0.0f && s3_0 <= 1.0f);
    if (tile_flags & 16) {
        dim3 grid(3, 240 / 16, div_up(y_hi - y_lo, 8));
        if (unit) {
            conv3x3_s2_igemm_bk64_kernel<8, 16, 4, 64, 2, 2, 2, 2, true><<<grid, 128, SMEM_S2_BK64_128_64_S2, stream>>>(
                x, w, b, out, 272, 480, 240, 128, 192, y_lo, y_hi, y_out_base, s3_0, s3_2
            );
        } else {
            conv3x3_s2_igemm_bk64_kernel<8, 16, 4, 64, 2, 2, 2, 2, false><<<grid, 128, SMEM_S2_BK64_128_64_S2, stream>>>(
                x, w, b, out, 272, 480, 240, 128, 192, y_lo, y_hi, y_out_base, s3_0, s3_2
            );
        }
    } else {
        dim3 grid(2, 240 / 16, div_up(y_hi - y_lo, 8));
        if (unit) {
            conv3x3_s2_igemm_bk32_kernel<8, 16, 4, 96, 2, 3, 2, true><<<grid, 192, SMEM_S2_BK32_128_96_S3, stream>>>(
                x, w, b, out, 272, 480, 240, 128, 192, y_lo, y_hi, y_out_base, s3_0, s3_2
            );
        } else {
            conv3x3_s2_igemm_bk32_kernel<8, 16, 4, 96, 2, 3, 2, false><<<grid, 192, SMEM_S2_BK32_128_96_S3, stream>>>(
                x, w, b, out, 272, 480, 240, 128, 192, y_lo, y_hi, y_out_base, s3_0, s3_2
            );
        }
    }
}

} // namespace

// -----------------------------------------------------------------------------
// Exported C ABI
// -----------------------------------------------------------------------------

extern "C" {

struct FeatureL2Weights {
    const void* w1;  // [64, 64] FP16
    const float* b1; // [64] FP32
    float s1_2;

    const void* w2;  // [1, 9, 64, 64] FP16
    const float* b2; // [64] FP32

    float s2_0;
    const void* w3;  // [1, 9, 128, 64] FP16
    const float* b3; // [128] FP32
    float s2_2;

    const void* w4;  // [2, 9, 128, 64] FP16
    const float* b4; // [128] FP32

    float s3_0;
    const void* w5;  // [2, 9, 192, 64] FP16
    const float* b5; // [192] FP32
    float s3_2;

    const void* w6;  // [3, 9, 192, 64] FP16
    const float* b6; // [192] FP32
};

__declspec(dllexport) int feature_l2_init(void) {
    // Explicitly opt into 100 KB SMEM carveout on SM89 so all <= 48 KB kernels
    // deterministically achieve 2 CTAs/SM (100,352 B <= 102,400 B with 1 KB driver reservation).
    auto set_max_smem = [](const void* fn) -> cudaError_t {
        return cudaFuncSetAttribute(
            fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared
        );
    };
    cudaError_t err = cudaSuccess;
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv1_phase16_kernel<2>))) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv1_phase16_kernel<3>))) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s1_bk64_hybrid_kernel<8, 16, 4, 64, 2, 2, 3, 2>))) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s1_bk64_hybrid_kernel<8, 16, 4, 64, 2, 2, 2, 2>))) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s2_igemm_bk64_kernel<4, 16, 4, 128, 1, 4, 2, 2, true>))) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s2_igemm_bk64_kernel<4, 16, 4, 128, 1, 4, 2, 2, false>))) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s2_igemm_bk64_kernel<8, 16, 4, 64, 2, 2, 2, 2, true>))) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s2_igemm_bk64_kernel<8, 16, 4, 64, 2, 2, 2, 2, false>))) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s2_igemm_bk32_kernel<8, 16, 4, 96, 2, 3, 2, true>))) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s2_igemm_bk32_kernel<8, 16, 4, 96, 2, 3, 2, false>))) != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaSuccess);
}

__declspec(dllexport) int feature_l2_query_occupancy(int* out_blocks_6) {
    if (!out_blocks_6) return static_cast<int>(cudaErrorInvalidValue);
    cudaError_t err = cudaSuccess;
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out_blocks_6[0], conv1_phase16_kernel<2>, 128, SMEM_C1_DB)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out_blocks_6[1], conv3x3_s1_bk64_hybrid_kernel<8, 16, 4, 64, 2, 2, 3, 2>, 128, SMEM_S1_8x16_N64_S3)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out_blocks_6[2], conv3x3_s1_bk64_hybrid_kernel<8, 16, 4, 64, 2, 2, 2, 2>, 128, SMEM_S1_8x16_N64_S2)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out_blocks_6[3], conv3x3_s2_igemm_bk64_kernel<4, 16, 4, 128, 1, 4, 2, 2, true>, 128, SMEM_S2_BK64_64_128_S2)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out_blocks_6[4], conv3x3_s2_igemm_bk32_kernel<8, 16, 4, 96, 2, 3, 2, true>, 192, SMEM_S2_BK32_128_96_S3)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out_blocks_6[5], conv3x3_s2_igemm_bk64_kernel<8, 16, 4, 64, 2, 2, 2, 2, true>, 128, SMEM_S2_BK64_128_64_S2)) != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaSuccess);
}

__declspec(dllexport) size_t feature_l2_workspace_bytes(int num_bands, int mode) {
    if (mode == 3 || num_bands <= 1) {
        size_t a1 = align256(static_cast<size_t>(544) * 960 * 64 * 2);
        size_t a2 = align256(static_cast<size_t>(272) * 480 * 128 * 2);
        size_t a3 = align256(static_cast<size_t>(136) * 240 * 192 * 2);
        return a1 + a2 + a3;
    }
    int b1 = 544 / num_bands;
    int b2 = 272 / num_bands;
    size_t a1 = align256(static_cast<size_t>(b1 + 2) * 960 * 64 * 2);
    size_t a2 = (mode == 4)
        ? align256(static_cast<size_t>(272) * 480 * 128 * 2)
        : align256(static_cast<size_t>(b2 + 2) * 480 * 128 * 2);
    size_t a3 = align256(static_cast<size_t>(136) * 240 * 192 * 2);
    if (mode == 4) {
        size_t reg0 = (a1 > a3) ? a1 : a3;
        return reg0 + a2;
    }
    return a1 + a2 + a3;
}

__declspec(dllexport) int feature_l2_run(
    const void* x_phase16,
    const FeatureL2Weights* w,
    void* workspace,
    void* out_level1,
    void* out_level2,
    void* out_level3,
    int num_bands,
    int mode,
    int tile_flags,
    void* cuda_stream
) {
    if (!x_phase16 || !w || !workspace || !out_level1 || !out_level2 || !out_level3) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    const __half* x0 = reinterpret_cast<const __half*>(x_phase16);
    __half* l1 = reinterpret_cast<__half*>(out_level1);
    __half* l2 = reinterpret_cast<__half*>(out_level2);
    __half* l3 = reinterpret_cast<__half*>(out_level3);

    const __half* w1 = reinterpret_cast<const __half*>(w->w1);
    const __half* w2 = reinterpret_cast<const __half*>(w->w2);
    const __half* w3 = reinterpret_cast<const __half*>(w->w3);
    const __half* w4 = reinterpret_cast<const __half*>(w->w4);
    const __half* w5 = reinterpret_cast<const __half*>(w->w5);
    const __half* w6 = reinterpret_cast<const __half*>(w->w6);

    const bool c2_s2 = (tile_flags & 2) != 0;
    const bool c4_s2 = (tile_flags & 4) != 0;
    const bool c6_s2 = (tile_flags & 8) != 0;

    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);

    if (mode == 3 || num_bands <= 1) {
        size_t a1_bytes = align256(static_cast<size_t>(544) * 960 * 64 * 2);
        size_t a2_bytes = align256(static_cast<size_t>(272) * 480 * 128 * 2);
        __half* a1 = reinterpret_cast<__half*>(ws);
        __half* a2 = reinterpret_cast<__half*>(ws + a1_bytes);
        __half* a3 = reinterpret_cast<__half*>(ws + a1_bytes + a2_bytes);

        launch_conv1(x0, w1, w->b1, a1, 0, 544, 0, w->s1_2, tile_flags, stream);
        launch_conv_s1(a1, w2, w->b2, l1, 960, 64, 64, 0, 544, 0, 0, 544, c2_s2, stream);
        launch_conv3(l1, w3, w->b3, a2, 0, 272, 0, w->s2_0, w->s2_2, stream);
        launch_conv_s1(a2, w4, w->b4, l2, 480, 128, 128, 0, 272, 0, 0, 272, c4_s2, stream);
        launch_conv5(l2, w5, w->b5, a3, 0, 136, 0, w->s3_0, w->s3_2, tile_flags, stream);
        launch_conv_s1(a3, w6, w->b6, l3, 240, 192, 192, 0, 136, 0, 0, 136, c6_s2, stream);
        return static_cast<int>(cudaGetLastError());
    }

    if (544 % num_bands != 0 || (544 / num_bands) % 4 != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int B1 = 544 / num_bands;
    const int B2 = 272 / num_bands;

    if (mode == 4) {
        size_t a1_bytes = align256(static_cast<size_t>(B1 + 2) * 960 * 64 * 2);
        size_t a3_bytes = align256(static_cast<size_t>(136) * 240 * 192 * 2);
        size_t reg0 = (a1_bytes > a3_bytes) ? a1_bytes : a3_bytes;
        __half* scratch_a1 = reinterpret_cast<__half*>(ws);
        __half* scratch_a3 = reinterpret_cast<__half*>(ws);
        __half* full_a2 = reinterpret_cast<__half*>(ws + reg0);

        for (int b = 0; b < num_bands; ++b) {
            const int y1_lo = b * B1;
            const int y1_hi = (b + 1) * B1;
            const int a1_lo = (y1_lo > 0) ? (y1_lo - 1) : 0;
            const int a1_hi = (y1_hi < 544) ? (y1_hi + 1) : 544;
            const int y2_lo = b * B2;
            const int y2_hi = (b + 1) * B2;

            launch_conv1(x0, w1, w->b1, scratch_a1, a1_lo, a1_hi, a1_lo, w->s1_2, tile_flags, stream);
            launch_conv_s1(scratch_a1, w2, w->b2, l1, 960, 64, 64, y1_lo, y1_hi, a1_lo, a1_lo, a1_hi, c2_s2, stream);
            launch_conv3(l1, w3, w->b3, full_a2, y2_lo, y2_hi, 0, w->s2_0, w->s2_2, stream);
        }
        launch_conv_s1(full_a2, w4, w->b4, l2, 480, 128, 128, 0, 272, 0, 0, 272, c4_s2, stream);
        launch_conv5(l2, w5, w->b5, scratch_a3, 0, 136, 0, w->s3_0, w->s3_2, tile_flags, stream);
        launch_conv_s1(scratch_a3, w6, w->b6, l3, 240, 192, 192, 0, 136, 0, 0, 136, c6_s2, stream);
        return static_cast<int>(cudaGetLastError());
    }

    const size_t a1_bytes = align256(static_cast<size_t>(B1 + 2) * 960 * 64 * 2);
    const size_t a2_bytes = align256(static_cast<size_t>(B2 + 2) * 480 * 128 * 2);
    __half* scratch_a1 = reinterpret_cast<__half*>(ws);
    __half* scratch_a2 = reinterpret_cast<__half*>(ws + a1_bytes);
    __half* scratch_a3 = reinterpret_cast<__half*>(ws + a1_bytes + a2_bytes);

    int prev_y3_hi = 0;
    int prev_l3_hi = 0;

    for (int b = 0; b < num_bands; ++b) {
        const int y1_lo = b * B1;
        const int y1_hi = (b + 1) * B1;
        const int a1_lo = (y1_lo > 0) ? (y1_lo - 1) : 0;
        const int a1_hi = (y1_hi < 544) ? (y1_hi + 1) : 544;

        launch_conv1(x0, w1, w->b1, scratch_a1, a1_lo, a1_hi, a1_lo, w->s1_2, tile_flags, stream);
        launch_conv_s1(scratch_a1, w2, w->b2, l1, 960, 64, 64, y1_lo, y1_hi, a1_lo, a1_lo, a1_hi, c2_s2, stream);

        const int y2_lo = b * B2;
        const int y2_hi = (b + 1) * B2;
        launch_conv3(l1, w3, w->b3, scratch_a2, y2_lo, y2_hi, y2_lo - 2, w->s2_0, w->s2_2, stream);

        const int l2_lo = (b == 0) ? 0 : (y2_lo - 1);
        const int l2_hi = (b == num_bands - 1) ? 272 : (y2_hi - 1);
        const int a2_in_base = y2_lo - 2;
        const int a2_vlo = (b == 0) ? 0 : (y2_lo - 2);
        const int a2_vhi = y2_hi;
        launch_conv_s1(scratch_a2, w4, w->b4, l2, 480, 128, 128, l2_lo, l2_hi, a2_in_base, a2_vlo, a2_vhi, c4_s2, stream);

        if (b + 1 < num_bands) {
            constexpr size_t TWO_A2_ROWS_BYTES = static_cast<size_t>(2) * 480 * 128 * 2;
            cudaMemcpyAsync(
                scratch_a2,
                scratch_a2 + static_cast<size_t>(B2) * 480 * 128,
                TWO_A2_ROWS_BYTES,
                cudaMemcpyDeviceToDevice,
                stream
            );
        }

        if (mode == 1 || mode == 2) {
            const int y3_lo = prev_y3_hi;
            const int y3_hi = (b == num_bands - 1) ? 136 : (l2_hi / 2);
            if (y3_hi > y3_lo) {
                launch_conv5(l2, w5, w->b5, scratch_a3, y3_lo, y3_hi, 0, w->s3_0, w->s3_2, tile_flags, stream);
            }
            prev_y3_hi = y3_hi;

            if (mode == 2) {
                const int l3_lo = prev_l3_hi;
                const int l3_hi = (b == num_bands - 1) ? 136 : (y3_hi - 1);
                if (l3_hi > l3_lo) {
                    launch_conv_s1(scratch_a3, w6, w->b6, l3, 240, 192, 192, l3_lo, l3_hi, 0, 0, y3_hi, c6_s2, stream);
                }
                prev_l3_hi = l3_hi;
            }
        }
    }

    if (mode == 0) {
        launch_conv5(l2, w5, w->b5, scratch_a3, 0, 136, 0, w->s3_0, w->s3_2, tile_flags, stream);
        launch_conv_s1(scratch_a3, w6, w->b6, l3, 240, 192, 192, 0, 136, 0, 0, 136, c6_s2, stream);
    } else if (mode == 1) {
        launch_conv_s1(scratch_a3, w6, w->b6, l3, 240, 192, 192, 0, 136, 0, 0, 136, c6_s2, stream);
    }

    return static_cast<int>(cudaGetLastError());
}

__declspec(dllexport) int feature_l2_run_layer(
    int layer_id,
    const void* x_phase16,
    const FeatureL2Weights* w,
    void* workspace,
    void* out_level1,
    void* out_level2,
    void* out_level3,
    int tile_flags,
    void* cuda_stream
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    const __half* x0 = reinterpret_cast<const __half*>(x_phase16);
    __half* l1 = reinterpret_cast<__half*>(out_level1);
    __half* l2 = reinterpret_cast<__half*>(out_level2);
    __half* l3 = reinterpret_cast<__half*>(out_level3);
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    size_t a1_bytes = align256(static_cast<size_t>(544) * 960 * 64 * 2);
    size_t a2_bytes = align256(static_cast<size_t>(272) * 480 * 128 * 2);
    __half* a1 = reinterpret_cast<__half*>(ws);
    __half* a2 = reinterpret_cast<__half*>(ws + a1_bytes);
    __half* a3 = reinterpret_cast<__half*>(ws + a1_bytes + a2_bytes);

    switch (layer_id) {
        case 1: launch_conv1(x0, (const __half*)w->w1, w->b1, a1, 0, 544, 0, w->s1_2, tile_flags, stream); break;
        case 2: launch_conv_s1(a1, (const __half*)w->w2, w->b2, l1, 960, 64, 64, 0, 544, 0, 0, 544, (tile_flags & 2) != 0, stream); break;
        case 3: launch_conv3(l1, (const __half*)w->w3, w->b3, a2, 0, 272, 0, w->s2_0, w->s2_2, stream); break;
        case 4: launch_conv_s1(a2, (const __half*)w->w4, w->b4, l2, 480, 128, 128, 0, 272, 0, 0, 272, (tile_flags & 4) != 0, stream); break;
        case 5: launch_conv5(l2, (const __half*)w->w5, w->b5, a3, 0, 136, 0, w->s3_0, w->s3_2, tile_flags, stream); break;
        case 6: launch_conv_s1(a3, (const __half*)w->w6, w->b6, l3, 240, 192, 192, 0, 136, 0, 0, 136, (tile_flags & 8) != 0, stream); break;
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
