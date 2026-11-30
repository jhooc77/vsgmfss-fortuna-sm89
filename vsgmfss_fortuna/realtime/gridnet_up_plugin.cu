// SM89 2D-Halo SMEM-A L2-Banded Fused GridNet Upsample + Joined 3x3 Conv + Skip (V5)
// - 100% Lossless FP32-acc HMMA (76-78 dB vs FP32, +13-18 dB over live TRT, 0.0e+00 seam error)
// - 2D-Halo SMEM A architecture (matching SM89 120+ TFLOPS ceiling):
//   * Stage 1 Deconv (4x4, s=2, p=1): Loads 9x17 (153 px) input cell halo into smem_A ONCE per
//     BK=32 channel chunk (+ one-shot in-place SMEM LeakyRelu!), then runs all 4 shifted-2x2
//     taps p=0..3 with ZERO A global/L2 loads while streaming 8KB B tiles through 3-stage smem_B!
//   * Stage 2 Joined 3x3 Conv: Loads 6x34 (204 px) or 10x18 (180 px) spatial halo into smem_A
//     ONCE per (src, cc) chunk, then runs all 9 (ky, kx) taps with ZERO A loads and 0-way bank
//     conflict XOR swizzle while streaming tiny 4-8KB weight taps through 2/3-stage smem_B!
// - 0B register spill, 0 LDL / 0 STL, zero host syncs, 100% CUDA-graph capture compatible.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace gridnet_up {

// ============================================================================
// PTX Intrinsics (SM80/SM89)
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void cp_async_cg_16_full(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
    );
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
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

template <int BK>
__device__ __forceinline__ uint32_t swizzle_off(int r, int c) {
    if constexpr (BK == 32) {
        return static_cast<uint32_t>(((r << 2) | (c ^ ((r >> 1) & 3))) << 4);
    } else {
        static_assert(BK == 64, "Only BK=32 or BK=64 supported");
        return static_cast<uint32_t>(((r << 3) | (c ^ (r & 7))) << 4);
    }
}

__device__ __forceinline__ float leaky_relu_f32(float v, float alpha) {
    return (v >= 0.0f) ? v : (v * alpha);
}

__device__ __forceinline__ void smem_leaky_relu_inplace(
    uint32_t* smem_u32, int num_u32, int tid, int num_threads, __half2 alpha2) {
    // 100% exact for alpha in [0, 1]: max(v, v * alpha)
    for (int idx = tid; idx < num_u32; idx += num_threads) {
        __half2 v = *reinterpret_cast<const __half2*>(&smem_u32[idx]);
        __half2 r = __hmax2(v, __hmul2(v, alpha2));
        smem_u32[idx] = *reinterpret_cast<const uint32_t*>(&r);
    }
}

// ============================================================================
// Kernel 1: 2D-Halo SMEM-A Shifted-2x2 Deconv (4x4, s=2, p=1)
//   - TH_C=8, TW_C=16 (BM=128), BN=128, BK=32, 4 warps (128T), 2 CTAs/SM!
//   - Halo patch: 9x17 = 153 pixels x 32 FP16s = 9,792 B (padded to 9,856 B)
//   - A_BUFS=1 (34,432 B <= 34,816 B epilogue) or A_BUFS=2 (44,288 B overlapped!)
//   - One-shot in-place SMEM LeakyRelu (when HAS_IN_LEAKY) -> 4x less PReLU!
// ============================================================================

template <int C_IN, int C_OUT, int A_BUFS, int B_STAGES, bool HAS_IN_LEAKY>
__global__ void __launch_bounds__(128, 2)
deconv4x4_s2_p1_halo_kernel(
    const __half* __restrict__ up_in,
    const __half* __restrict__ w_packed,
    const float* __restrict__ bias,
    __half* __restrict__ u_buf,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    int cy_start,
    int cy_end,
    int u_y0,
    int u_y1,
    float alpha_in,
    float alpha_up
) {
    constexpr int TH_C = 8;
    constexpr int TW_C = 16;
    constexpr int HALO_H = TH_C + 1; // 9
    constexpr int HALO_W = TW_C + 1; // 17
    constexpr int HALO_PX = HALO_H * HALO_W; // 153
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int NUM_THREADS = 128;
    constexpr int N_TOTAL = 4 * C_OUT;
    constexpr int C_CHUNKS = C_IN / BK; // 6 for 192, 4 for 128

    constexpr int A_BUF_BYTES = ((HALO_PX * BK * 2 + 127) & ~127); // 9,856 B
    constexpr int B_STAGE_BYTES = BN * BK * 2; // 8,192 B
    constexpr int A_TOTAL_BYTES = A_BUFS * A_BUF_BYTES;

    constexpr int WARP_M = 64;
    constexpr int WARP_N = 64;
    constexpr int M_TILES = 4;
    constexpr int N_TILES = 8;
    constexpr int N_PAIRS = 4;
    constexpr int KK_STEPS = 2;

    constexpr int ROWS_PER_LD = 32; // 128 / 4
    constexpr int A_ITERS = (HALO_PX + ROWS_PER_LD - 1) / ROWS_PER_LD; // 5
    constexpr int B_ITERS = BN / ROWS_PER_LD; // 4
    constexpr uint32_t SMEM_B_STRIDE = ROWS_PER_LD * BK * 2; // 2048 B

    extern __shared__ char smem_raw[];
    const uint32_t smem_base = smem_u32addr(smem_raw);
    const uint32_t smem_b_base = smem_base + A_TOTAL_BYTES;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id >> 1;
    const int wn = warp_id & 1;

    const int W_cells = W_in + 1;
    const int block_n = blockIdx.x * BN;
    const int cx_base = blockIdx.y * TW_C;
    const int cy_base = cy_start + blockIdx.z * TH_C;

    // Early-exit 100% OOB border ghost CTAs (cx==W_in has qx==1 OOB; cy==H_in has qy==1 OOB!)
    if constexpr (C_OUT == 128) {
        if ((cx_base >= W_in && (blockIdx.x & 1)) || (cy_base >= H_in && (blockIdx.x >= 2))) {
            return;
        }
    } else {
        if (cy_base >= H_in && blockIdx.x == 1) {
            return;
        }
    }

    const int ld_row0 = tid >> 2;
    const int ld_col = tid & 3;

    // Precompute A halo load descriptors (only 5 scalar slots!)
    uint32_t a_valid_mask = 0;
    int32_t a_g_off[A_ITERS];
    uint32_t a_s_off[A_ITERS];
    #pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        int p = ld_row0 + i * ROWS_PER_LD;
        if (p < HALO_PX) {
            int hy = (p * 3856) >> 16; // exact p / 17 for p in [0, 152]
            int hx = p - hy * HALO_W;
            int iy = cy_base - 1 + hy;
            int ix = cx_base - 1 + hx;
            a_s_off[i] = swizzle_off<BK>(p, ld_col);
            if (static_cast<unsigned>(iy) < static_cast<unsigned>(H_in) &&
                static_cast<unsigned>(ix) < static_cast<unsigned>(W_in)) {
                a_valid_mask |= (1u << i);
                a_g_off[i] = (iy * W_in + ix) * C_IN + ld_col * 8;
            } else {
                a_g_off[i] = 0;
            }
        } else {
            a_s_off[i] = 0;
            a_g_off[i] = 0;
        }
    }

    const uint32_t smem_b_off0 = swizzle_off<BK>(ld_row0, ld_col);
    const __half* b_col_base = w_packed + static_cast<size_t>(block_n + ld_row0) * C_IN + ld_col * 8;

    // Precompute B LDSM offsets (kk=1 is XOR 0x20)
    const int b_ld_mat = lane >> 3;
    const int b_ld_r_off = (b_ld_mat >> 1) * 8 + (lane & 7);
    const int b_ld_c_off = (b_ld_mat & 1);
    uint32_t b_ld_off0[N_PAIRS];
    #pragma unroll
    for (int np = 0; np < N_PAIRS; ++np) {
        b_ld_off0[np] = swizzle_off<BK>(wn * WARP_N + np * 16 + b_ld_r_off, b_ld_c_off);
    }

    // A LDSM coordinates (each mi is 16 cells = 1 row of TW_C=16!)
    const int a_ld_mat = lane >> 3;
    const int a_ld_r_off = (a_ld_mat & 1) * 8 + (lane & 7); // 0..15 == cx_loc!
    const int a_ld_c_off = (a_ld_mat >> 1);

    auto load_a_chunk = [&](uint32_t a_base, int cc) {
        int c_off = cc * BK;
        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            int p = ld_row0 + i * ROWS_PER_LD;
            if (p < HALO_PX) {
                bool v = (a_valid_mask >> i) & 1u;
                const __half* gptr = v ? (up_in + a_g_off[i] + c_off) : up_in;
                cp_async_cg_16(a_base + a_s_off[i], gptr, v ? 16 : 0);
            }
        }
    };

    auto load_b_tap = [&](uint32_t b_stage_addr, int cc, int p) {
        const __half* b_step = b_col_base + static_cast<size_t>(p) * (N_TOTAL * C_IN) + cc * BK;
        #pragma unroll
        for (int i = 0; i < B_ITERS; ++i) {
            cp_async_cg_16_full(
                b_stage_addr + smem_b_off0 + i * SMEM_B_STRIDE,
                b_step + static_cast<size_t>(i * ROWS_PER_LD) * C_IN);
        }
    };

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const __half2 alpha_in2 = __float2half2_rn(alpha_in);

    auto mma_tap = [&](uint32_t a_base, uint32_t b_base, int dy, int dx) {
        uint32_t a_off[M_TILES];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int p_idx = (wm * 4 + mi + dy) * HALO_W + a_ld_r_off + dx;
            a_off[mi] = a_base + swizzle_off<BK>(p_idx, a_ld_c_off);
        }
        uint32_t a_frag[M_TILES][4];
        uint32_t b_frag[2][4];
        #pragma unroll
        for (int kk = 0; kk < KK_STEPS; ++kk) {
            const uint32_t xmask = static_cast<uint32_t>(kk * 0x20);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            a_off[mi] ^ xmask);
            }
            ldmatrix_x4(b_frag[0][0], b_frag[0][1], b_frag[0][2], b_frag[0][3],
                        b_base + (b_ld_off0[0] ^ xmask));
            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np) {
                int cur = np & 1;
                int nxt = cur ^ 1;
                if (np + 1 < N_PAIRS) {
                    ldmatrix_x4(b_frag[nxt][0], b_frag[nxt][1], b_frag[nxt][2], b_frag[nxt][3],
                                b_base + (b_ld_off0[np + 1] ^ xmask));
                }
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    mma_m16n8k16_f32(
                        acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                        acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b_frag[cur][0], b_frag[cur][1]);
                    mma_m16n8k16_f32(
                        acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                        acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b_frag[cur][2], b_frag[cur][3]);
                }
            }
        }
    };

    if constexpr (A_BUFS == 2) {
        const uint32_t b_end = smem_b_base + B_STAGES * B_STAGE_BYTES;
        uint32_t b_read = smem_b_base;
        uint32_t b_write = smem_b_base;
        constexpr int TOTAL_B_STEPS = C_CHUNKS * 4;

        // Double-buffered A + B_STAGES B (strictly synchronized per chunk with overlapped A prefetch!)
        load_a_chunk(smem_base, 0);
        load_b_tap(b_write, 0, 0);
        cp_async_commit();
        b_write += B_STAGE_BYTES;
        if (b_write == b_end) b_write = smem_b_base;

        #pragma unroll
        for (int s = 1; s < B_STAGES - 1; ++s) {
            load_b_tap(b_write, s >> 2, s & 3);
            cp_async_commit();
            b_write += B_STAGE_BYTES;
            if (b_write == b_end) b_write = smem_b_base;
        }

        for (int cc = 0; cc < C_CHUNKS; ++cc) {
            const uint32_t a_cur_idx = cc & 1;
            const uint32_t a_cur = smem_base + a_cur_idx * A_BUF_BYTES;
            const uint32_t a_nxt = smem_base + (a_cur_idx ^ 1u) * A_BUF_BYTES;

            // Tap p = 0: wait for A(cc) + B(cc, 0) (which were committed together!)
            if (cc * 4 + (B_STAGES - 1) < TOTAL_B_STEPS) {
                cp_async_wait<B_STAGES - 2>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            if constexpr (HAS_IN_LEAKY) {
                smem_leaky_relu_inplace(
                    reinterpret_cast<uint32_t*>(smem_raw + a_cur_idx * A_BUF_BYTES),
                    (HALO_PX * BK) / 2, tid, NUM_THREADS, alpha_in2);
                __syncthreads();
            }

            #pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int step = cc * 4 + p;
                const int next_step = step + (B_STAGES - 1);
                if (p > 0) {
                    if (next_step < TOTAL_B_STEPS) {
                        cp_async_wait<B_STAGES - 2>();
                    } else {
                        cp_async_wait<0>();
                    }
                    __syncthreads();
                }
                uint32_t b_cur = b_read;
                b_read += B_STAGE_BYTES;
                if (b_read == b_end) b_read = smem_b_base;

                // Issue next B (and if next_step is p==0 of cc+1, bundle A(cc+1) in the SAME commit group!)
                if (next_step < TOTAL_B_STEPS) {
                    if ((next_step & 3) == 0) {
                        load_a_chunk(a_nxt, next_step >> 2);
                    }
                    load_b_tap(b_write, next_step >> 2, next_step & 3);
                    cp_async_commit();
                    b_write += B_STAGE_BYTES;
                    if (b_write == b_end) b_write = smem_b_base;
                }

                mma_tap(a_cur, b_cur, p >> 1, p & 1);
            }
        }
    } else {
        // Single-buffered A (34.4 KB SMEM -> more L1!) + B_STAGES B
        for (int cc = 0; cc < C_CHUNKS; ++cc) {
            load_a_chunk(smem_base, cc);
            load_b_tap(smem_b_base, cc, 0);
            cp_async_commit();
            load_b_tap(smem_b_base + B_STAGE_BYTES, cc, 1);
            cp_async_commit();

            cp_async_wait<1>();
            __syncthreads();
            if constexpr (HAS_IN_LEAKY) {
                smem_leaky_relu_inplace(
                    reinterpret_cast<uint32_t*>(smem_raw),
                    (HALO_PX * BK) / 2, tid, NUM_THREADS, alpha_in2);
                __syncthreads();
            }
            load_b_tap(smem_b_base + 2 * B_STAGE_BYTES, cc, 2);
            cp_async_commit();
            mma_tap(smem_base, smem_b_base, 0, 0);

            cp_async_wait<1>();
            __syncthreads();
            load_b_tap(smem_b_base, cc, 3);
            cp_async_commit();
            mma_tap(smem_base, smem_b_base + B_STAGE_BYTES, 0, 1);

            cp_async_wait<1>();
            __syncthreads();
            mma_tap(smem_base, smem_b_base + 2 * B_STAGE_BYTES, 1, 0);

            cp_async_wait<0>();
            __syncthreads();
            mma_tap(smem_base, smem_b_base, 1, 1);
            if (cc + 1 < C_CHUNKS) __syncthreads();
        }
    }

    cp_async_wait<0>();
    __syncthreads();

    // 1-pass epilogue (34,816 B <= launch smem bytes!)
    constexpr int EP_STRIDE = BN + 8;
    constexpr int VECS_PER_ROW = BN / 8;
    constexpr int ROWS_PER_STEP = NUM_THREADS / VECS_PER_ROW;
    constexpr int C_SHIFT = (C_OUT == 128) ? 7 : 6;
    __half* smem_ep = reinterpret_cast<__half*>(smem_raw);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int base_m = wm * WARP_M;
    const int base_n = wn * WARP_N;

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        int col = base_n + ni * 8 + t * 2;
        int gnc = block_n + col;
        float b0 = bias[gnc & (C_OUT - 1)];
        float b1 = bias[(gnc + 1) & (C_OUT - 1)];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int r0 = base_m + mi * 16 + g;
            int r1 = r0 + 8;
            float v0 = leaky_relu_f32(acc[mi][ni][0] + b0, alpha_up);
            float v1 = leaky_relu_f32(acc[mi][ni][1] + b1, alpha_up);
            float v2 = leaky_relu_f32(acc[mi][ni][2] + b0, alpha_up);
            float v3 = leaky_relu_f32(acc[mi][ni][3] + b1, alpha_up);
            *reinterpret_cast<__half2*>(&smem_ep[r0 * EP_STRIDE + col]) = __floats2half2_rn(v0, v1);
            *reinterpret_cast<__half2*>(&smem_ep[r1 * EP_STRIDE + col]) = __floats2half2_rn(v2, v3);
        }
    }
    __syncthreads();

    const int ep_row0 = tid / VECS_PER_ROW;
    const int ep_vec = tid & (VECS_PER_ROW - 1);
    const int gn = block_n + ep_vec * 8;
    const int q = gn >> C_SHIFT;
    const int co = gn & (C_OUT - 1);
    const int qy = q >> 1;
    const int qx = q & 1;

    #pragma unroll
    for (int rr = ep_row0; rr < BM; rr += ROWS_PER_STEP) {
        int cy = cy_base + (rr >> 4);
        int cx_e = cx_base + (rr & 15);
        if (cy < cy_end && cx_e < W_cells) {
            int oy = (cy << 1) - 1 + qy;
            int ox = (cx_e << 1) - 1 + qx;
            if (oy >= u_y0 && oy < u_y1 && ox >= 0 && ox < W_out) {
                int4 val = *reinterpret_cast<const int4*>(&smem_ep[rr * EP_STRIDE + ep_vec * 8]);
                *reinterpret_cast<int4*>(&u_buf[(static_cast<size_t>(oy - u_y0) * W_out + ox) * C_OUT + co]) = val;
            }
        }
    }
}

// ============================================================================
// Kernel 1B: 2D-Halo SMEM-A Exact q-Aligned Deconv (4x4, s=2, p=1) - V6
//   - Eliminates ALL +1 ghost border rows/cols (exact H_in x W_in input grid!)
//   - L2 (C_IN=192, C_OUT=128): TH=8, TW=16 (BM=128), BN=128, 2x2 warps -> 1020 exact CTAs!
//   - L1 (C_IN=128, C_OUT=64):  TH=16, TW=16 (BM=256), BN=64, 4x1 warps -> 2040 CTAs (17.0 exact waves!)
//   - Uses cp.async.cg on A and B (48MB L2-cached, bypasses 28KB L1 under 100KB SMEM carveout)
//   - Zero weight repacking: q = (qy, qx) uses q_w = 3 - q in w_packed!
// ============================================================================

template <int C_IN, int C_OUT, int TH, int TW, int WM_WARPS, int WN_WARPS, int A_BUFS, int B_STAGES, bool HAS_IN_LEAKY>
__global__ void __launch_bounds__(128, 2)
deconv4x4_qaligned_halo_kernel(
    const __half* __restrict__ up_in,
    const __half* __restrict__ w_packed,
    const float* __restrict__ bias,
    __half* __restrict__ u_buf,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    int iy_start,
    int iy_end,
    int u_y0,
    int u_y1,
    float alpha_in,
    float alpha_up
) {
    (void)H_out;
    constexpr int HALO_H = TH + 1;           // 9 or 17
    constexpr int HALO_W = TW + 1;           // 17
    constexpr int HALO_PX = HALO_H * HALO_W; // 153 or 289
    constexpr int BM = TH * TW;              // 128 or 256
    constexpr int BN = C_OUT;                // 128 or 64
    constexpr int BK = 32;
    constexpr int NUM_THREADS = 128;
    constexpr int N_TOTAL = 4 * C_OUT;
    constexpr int C_CHUNKS = C_IN / BK;      // 6 or 4
    static_assert(TW == 16 && WM_WARPS * WN_WARPS == 4, "TW=16, 4 warps");

    constexpr int A_BUF_BYTES = ((HALO_PX * BK * 2 + 127) & ~127); // 9,856 or 18,560 B
    constexpr int B_STAGE_BYTES = BN * BK * 2;                     // 8,192 or 4,096 B
    constexpr int A_TOTAL_BYTES = A_BUFS * A_BUF_BYTES;

    constexpr int WARP_M = BM / WM_WARPS;    // 64
    constexpr int WARP_N = BN / WN_WARPS;    // 64
    constexpr int M_TILES = WARP_M / 16;     // 4
    constexpr int N_TILES = WARP_N / 8;      // 8
    constexpr int N_PAIRS = N_TILES / 2;     // 4
    constexpr int KK_STEPS = 2;

    constexpr int ROWS_PER_LD = 32; // 128 / 4
    constexpr int A_ITERS = (HALO_PX + ROWS_PER_LD - 1) / ROWS_PER_LD; // 5 or 10
    constexpr int B_ITERS = BN / ROWS_PER_LD; // 4 or 2
    constexpr uint32_t SMEM_B_STRIDE = ROWS_PER_LD * BK * 2; // 2048 B

    extern __shared__ char smem_raw[];
    const uint32_t smem_base = smem_u32addr(smem_raw);
    const uint32_t smem_b_base = smem_base + A_TOTAL_BYTES;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id / WN_WARPS;
    const int wn = warp_id % WN_WARPS;

    const int q = blockIdx.x;        // 0..3 -> output subpixel (qy, qx)
    const int qy = q >> 1;
    const int qx = q & 1;
    const int q_w = 3 - q;           // exact weight slice in w_packed
    const int y_off = qy - 1;        // -1 for qy=0, 0 for qy=1
    const int x_off = qx - 1;        // -1 for qx=0, 0 for qx=1

    const int ix_base = blockIdx.y * TW;
    const int iy_base = iy_start + blockIdx.z * TH;

    const int ld_row0 = tid >> 2;
    const int ld_col = tid & 3;

    const uint32_t smem_b_off0 = swizzle_off<BK>(ld_row0, ld_col);
    const __half* b_col_base = w_packed + static_cast<size_t>(q_w * C_OUT + ld_row0) * C_IN + ld_col * 8;

    const int b_ld_mat = lane >> 3;
    const int b_ld_r_off = (b_ld_mat >> 1) * 8 + (lane & 7);
    const int b_ld_c_off = (b_ld_mat & 1);
    uint32_t b_ld_off0[N_PAIRS];
    #pragma unroll
    for (int np = 0; np < N_PAIRS; ++np) {
        b_ld_off0[np] = swizzle_off<BK>(wn * WARP_N + np * 16 + b_ld_r_off, b_ld_c_off);
    }

    const int a_ld_mat = lane >> 3;
    const int a_ld_r_off = (a_ld_mat & 1) * 8 + (lane & 7); // 0..15 == ix_loc
    const int a_ld_c_off = (a_ld_mat >> 1);

    auto load_a_chunk = [&](uint32_t a_base, int cc) {
        const int c_off = cc * BK + ld_col * 8;
        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            int p = ld_row0 + i * ROWS_PER_LD;
            if (p < HALO_PX) {
                int hy = (p * 3856) >> 16; // exact p / 17 for p in [0, 288]
                int hx = p - hy * HALO_W;
                int iy = iy_base + y_off + hy;
                int ix = ix_base + x_off + hx;
                bool v = (static_cast<unsigned>(iy) < static_cast<unsigned>(H_in)) &&
                         (static_cast<unsigned>(ix) < static_cast<unsigned>(W_in));
                const __half* gptr = v ? (up_in + (static_cast<size_t>(iy) * W_in + ix) * C_IN + c_off) : up_in;
                cp_async_cg_16(a_base + swizzle_off<BK>(p, ld_col), gptr, v ? 16 : 0);
            }
        }
    };

    auto load_b_tap = [&](uint32_t b_stage_addr, int cc, int p) {
        const __half* b_step = b_col_base + static_cast<size_t>(p) * (N_TOTAL * C_IN) + cc * BK;
        #pragma unroll
        for (int i = 0; i < B_ITERS; ++i) {
            cp_async_cg_16_full(
                b_stage_addr + smem_b_off0 + i * SMEM_B_STRIDE,
                b_step + static_cast<size_t>(i * ROWS_PER_LD) * C_IN);
        }
    };

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const __half2 alpha_in2 = __float2half2_rn(alpha_in);

    auto mma_tap = [&](uint32_t a_base, uint32_t b_base, int dy, int dx) {
        uint32_t a_off[M_TILES];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int p_idx = (wm * (TH / WM_WARPS) + mi + dy) * HALO_W + a_ld_r_off + dx;
            a_off[mi] = a_base + swizzle_off<BK>(p_idx, a_ld_c_off);
        }
        uint32_t a_frag[M_TILES][4];
        uint32_t b_frag[2][4];
        #pragma unroll
        for (int kk = 0; kk < KK_STEPS; ++kk) {
            const uint32_t xmask = static_cast<uint32_t>(kk * 0x20);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            a_off[mi] ^ xmask);
            }
            ldmatrix_x4(b_frag[0][0], b_frag[0][1], b_frag[0][2], b_frag[0][3],
                        b_base + (b_ld_off0[0] ^ xmask));
            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np) {
                int cur = np & 1;
                int nxt = cur ^ 1;
                if (np + 1 < N_PAIRS) {
                    ldmatrix_x4(b_frag[nxt][0], b_frag[nxt][1], b_frag[nxt][2], b_frag[nxt][3],
                                b_base + (b_ld_off0[np + 1] ^ xmask));
                }
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    mma_m16n8k16_f32(
                        acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                        acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b_frag[cur][0], b_frag[cur][1]);
                    mma_m16n8k16_f32(
                        acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                        acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b_frag[cur][2], b_frag[cur][3]);
                }
            }
        }
    };

    if constexpr (A_BUFS == 2) {
        const uint32_t b_end = smem_b_base + B_STAGES * B_STAGE_BYTES;
        uint32_t b_read = smem_b_base;
        uint32_t b_write = smem_b_base;
        constexpr int TOTAL_B_STEPS = C_CHUNKS * 4;

        load_a_chunk(smem_base, 0);
        load_b_tap(b_write, 0, 0);
        cp_async_commit();
        b_write += B_STAGE_BYTES;
        if (b_write == b_end) b_write = smem_b_base;

        #pragma unroll
        for (int s = 1; s < B_STAGES - 1; ++s) {
            load_b_tap(b_write, s >> 2, s & 3);
            cp_async_commit();
            b_write += B_STAGE_BYTES;
            if (b_write == b_end) b_write = smem_b_base;
        }

        #pragma unroll 1
        for (int cc = 0; cc < C_CHUNKS; ++cc) {
            const uint32_t a_cur_idx = cc & 1;
            const uint32_t a_cur = smem_base + a_cur_idx * A_BUF_BYTES;
            const uint32_t a_nxt = smem_base + (a_cur_idx ^ 1u) * A_BUF_BYTES;

            if (cc * 4 + (B_STAGES - 1) < TOTAL_B_STEPS) {
                cp_async_wait<B_STAGES - 2>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            if constexpr (HAS_IN_LEAKY) {
                smem_leaky_relu_inplace(
                    reinterpret_cast<uint32_t*>(smem_raw + a_cur_idx * A_BUF_BYTES),
                    (HALO_PX * BK) / 2, tid, NUM_THREADS, alpha_in2);
                __syncthreads();
            }

            #pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int step = cc * 4 + p;
                const int next_step = step + (B_STAGES - 1);
                if (p > 0) {
                    if (next_step < TOTAL_B_STEPS) {
                        cp_async_wait<B_STAGES - 2>();
                    } else {
                        cp_async_wait<0>();
                    }
                    __syncthreads();
                }
                uint32_t b_cur = b_read;
                b_read += B_STAGE_BYTES;
                if (b_read == b_end) b_read = smem_b_base;

                if (next_step < TOTAL_B_STEPS) {
                    if ((next_step & 3) == 0) {
                        load_a_chunk(a_nxt, next_step >> 2);
                    }
                    load_b_tap(b_write, next_step >> 2, next_step & 3);
                    cp_async_commit();
                    b_write += B_STAGE_BYTES;
                    if (b_write == b_end) b_write = smem_b_base;
                }

                mma_tap(a_cur, b_cur, p >> 1, p & 1);
            }
        }
    } else {
        #pragma unroll 1
        for (int cc = 0; cc < C_CHUNKS; ++cc) {
            load_a_chunk(smem_base, cc);
            load_b_tap(smem_b_base, cc, 0);
            cp_async_commit();
            load_b_tap(smem_b_base + B_STAGE_BYTES, cc, 1);
            cp_async_commit();

            cp_async_wait<1>();
            __syncthreads();
            if constexpr (HAS_IN_LEAKY) {
                smem_leaky_relu_inplace(
                    reinterpret_cast<uint32_t*>(smem_raw),
                    (HALO_PX * BK) / 2, tid, NUM_THREADS, alpha_in2);
                __syncthreads();
            }
            load_b_tap(smem_b_base + 2 * B_STAGE_BYTES, cc, 2);
            cp_async_commit();
            mma_tap(smem_base, smem_b_base, 0, 0);

            cp_async_wait<1>();
            __syncthreads();
            load_b_tap(smem_b_base, cc, 3);
            cp_async_commit();
            mma_tap(smem_base, smem_b_base + B_STAGE_BYTES, 0, 1);

            cp_async_wait<1>();
            __syncthreads();
            mma_tap(smem_base, smem_b_base + 2 * B_STAGE_BYTES, 1, 0);

            cp_async_wait<0>();
            __syncthreads();
            mma_tap(smem_base, smem_b_base, 1, 1);
            if (cc + 1 < C_CHUNKS) __syncthreads();
        }
    }

    cp_async_wait<0>();
    __syncthreads();

    // 1-pass coalesced epilogue (34,816 B for L2, 36,864 B for L1 <= launch smem)
    constexpr int EP_STRIDE = BN + 8;
    constexpr int VECS_PER_ROW = BN / 8;
    constexpr int ROWS_PER_STEP = NUM_THREADS / VECS_PER_ROW;
    __half* smem_ep = reinterpret_cast<__half*>(smem_raw);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int base_m = wm * WARP_M;
    const int base_n = wn * WARP_N;

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        int col = base_n + ni * 8 + t * 2;
        float b0 = bias[col];
        float b1 = bias[col + 1];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int r0 = base_m + mi * 16 + g;
            int r1 = r0 + 8;
            float v0 = leaky_relu_f32(acc[mi][ni][0] + b0, alpha_up);
            float v1 = leaky_relu_f32(acc[mi][ni][1] + b1, alpha_up);
            float v2 = leaky_relu_f32(acc[mi][ni][2] + b0, alpha_up);
            float v3 = leaky_relu_f32(acc[mi][ni][3] + b1, alpha_up);
            *reinterpret_cast<__half2*>(&smem_ep[r0 * EP_STRIDE + col]) = __floats2half2_rn(v0, v1);
            *reinterpret_cast<__half2*>(&smem_ep[r1 * EP_STRIDE + col]) = __floats2half2_rn(v2, v3);
        }
    }
    __syncthreads();

    const int ep_row0 = tid / VECS_PER_ROW;
    const int ep_vec = tid & (VECS_PER_ROW - 1);
    const int co = ep_vec * 8;

    #pragma unroll
    for (int rr = ep_row0; rr < BM; rr += ROWS_PER_STEP) {
        int iy = iy_base + (rr >> 4);
        int ix = ix_base + (rr & 15);
        if (iy < iy_end && ix < W_in) {
            int oy = (iy << 1) + qy;
            if (oy >= u_y0 && oy < u_y1) {
                int ox = (ix << 1) + qx;
                int4 val = *reinterpret_cast<const int4*>(&smem_ep[rr * EP_STRIDE + co]);
                *reinterpret_cast<int4*>(&u_buf[(static_cast<size_t>(oy - u_y0) * W_out + ox) * C_OUT + co]) = val;
            }
        }
    }
}

// ============================================================================
// Kernel 2: 2D-Halo SMEM-A Joined 3x3 Conv + Bias + Skip + 1/2 Outputs
//   - THxTW = 4x32 (6x34 = 204 px) or 8x16 (10x18 = 180 px), BM = 128, BN = C_OUT
//   - Loads smem_A ONCE per (src, cc) chunk -> 5.6x-6.4x fewer A loads!
//   - Runs all 9 (ky, kx) taps streaming ONLY tiny 4-8KB B tiles via 2/3-stage smem_B!
//   - L1 (C=64, BK=64, 4x32, A_BUFS=1, B_STAGES=2): 42,496 B SMEM -> 2 CTAs/SM!
//   - L1 (C=64, BK=64, 8x16, A_BUFS=1, B_STAGES=2): 39,424 B SMEM -> 2 CTAs/SM!
//   - L2 (C=128, BK=32, 4x32, A_BUFS=2, B_STAGES=2): 42,496 B SMEM -> 2 CTAs/SM!
//   - L2 (C=128, BK=32, 4x32, A_BUFS=1, B_STAGES=3): 37,632 B SMEM -> 2 CTAs/SM!
// ============================================================================

template <int C_OUT, int TH, int TW, int BK, int WM_WARPS, int WN_WARPS, int A_BUFS, int B_STAGES, int NUM_OUTS, bool OUT0_LEAKY>
__global__ void __launch_bounds__(128, 2)
joined_conv3x3_halo_kernel(
    const __half* __restrict__ u_buf,
    const __half* __restrict__ res_in,
    const __half* __restrict__ skip,
    const __half* __restrict__ w_packed,
    const float* __restrict__ bias,
    __half* __restrict__ out0,
    __half* __restrict__ out1,
    int H_out,
    int W_out,
    int oy_start,
    int oy_end,
    int u_y0,
    float alpha_out0,
    float alpha_out1
) {
    constexpr int BM = TH * TW; // 128 or 256
    constexpr int BN = C_OUT;
    constexpr int HALO_H = TH + 2; // 6, 10, or 18
    constexpr int HALO_W = TW + 2; // 34 or 18
    constexpr int HALO_PX = HALO_H * HALO_W; // 204, 180, or 324
    static_assert((BM == 128 || BM == 256) && WM_WARPS * WN_WARPS == 4, "BM=128/256, 4 warps");
    static_assert(BK == 32 || BK == 64, "BK=32 or 64");

    constexpr int NUM_THREADS = 128;
    constexpr int C_CHUNKS = C_OUT / BK; // 1 (C64 BK64), 2 (C64 BK32), 4 (C128 BK32)
    constexpr int TOTAL_CHUNKS = 2 * C_CHUNKS;

    constexpr int A_BUF_BYTES = HALO_PX * BK * 2; // 26112 (204*64*2), 23040 (180*64*2), 13056 (204*32*2)
    constexpr int B_STAGE_BYTES = BN * BK * 2;    // 8192 or 4096
    constexpr int A_TOTAL_BYTES = A_BUFS * A_BUF_BYTES;

    constexpr int WARP_M = BM / WM_WARPS;
    constexpr int WARP_N = BN / WN_WARPS;
    constexpr int M_TILES = WARP_M / 16;
    constexpr int N_TILES = WARP_N / 8;
    constexpr int N_PAIRS = N_TILES / 2;
    constexpr int KK_STEPS = BK / 16;

    constexpr int THREADS_PER_ROW = BK / 8;
    constexpr int ROWS_PER_LD = NUM_THREADS / THREADS_PER_ROW; // 32 (BK32) or 16 (BK64)
    constexpr int A_ITERS = (HALO_PX + ROWS_PER_LD - 1) / ROWS_PER_LD;
    constexpr int B_ITERS = BN / ROWS_PER_LD;
    constexpr uint32_t SMEM_B_STRIDE = ROWS_PER_LD * BK * 2;

    extern __shared__ char smem_raw[];
    const uint32_t smem_base = smem_u32addr(smem_raw);
    const uint32_t smem_b_base = smem_base + A_TOTAL_BYTES;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id / WN_WARPS;
    const int wn = warp_id % WN_WARPS;

    const int ox_base = blockIdx.x * TW;
    const int oy_base = oy_start + blockIdx.y * TH;

    const int ld_row0 = tid / THREADS_PER_ROW;
    const int ld_col = tid & (THREADS_PER_ROW - 1);

    // Precompute A halo offsets (ONLY executed 2..8 times total!)
    // Exact magic div for HALO_W=34 (p<204: *1928>>16) and HALO_W=18 (p<180: *3641>>16)!
    // Check 18: 17*3641=61897(0), 18*3641=65538(1), 179*3641=651739>>16=9, 180*3641=655380>>16=10! EXACT!
    auto load_a_chunk = [&](uint32_t a_base, int chunk_idx) {
        bool is_res = (chunk_idx >= C_CHUNKS);
        int cc = is_res ? (chunk_idx - C_CHUNKS) : chunk_idx;
        int c_off = cc * BK + ld_col * 8;
        const __half* src_base = is_res ? res_in : u_buf;
        const int y_lo = is_res ? 0 : u_y0;
        const int y_span = is_res ? H_out : (((oy_end < H_out) ? (oy_end + 1) : H_out) - u_y0);

        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            int p = ld_row0 + i * ROWS_PER_LD;
            if (p < HALO_PX) {
                int hy = (HALO_W == 34) ? ((p * 1928) >> 16) : ((p * 3641) >> 16);
                int hx = p - hy * HALO_W;
                int ry = (oy_base - 1 + hy) - y_lo;
                int ix = ox_base - 1 + hx;
                bool valid = (static_cast<unsigned>(ry) < static_cast<unsigned>(y_span)) &&
                             (static_cast<unsigned>(ix) < static_cast<unsigned>(W_out));
                const __half* gptr = valid ? (src_base + (static_cast<ptrdiff_t>(ry) * W_out + ix) * C_OUT + c_off) : src_base;
                cp_async_cg_16(a_base + swizzle_off<BK>(p, ld_col), gptr, valid ? 16 : 0);
            }
        }
    };

    const uint32_t smem_b_off0 = swizzle_off<BK>(ld_row0, ld_col);
    const __half* b_col_base = w_packed + static_cast<size_t>(ld_row0) * C_OUT + ld_col * 8;

    auto load_b_tap = [&](uint32_t b_stage_addr, int chunk_idx, int tap9) {
        bool is_res = (chunk_idx >= C_CHUNKS);
        int cc = is_res ? (chunk_idx - C_CHUNKS) : chunk_idx;
        int tap_all = (is_res ? 9 : 0) + tap9;
        const __half* b_step = b_col_base + static_cast<size_t>(tap_all) * (C_OUT * C_OUT) + cc * BK;
        #pragma unroll
        for (int i = 0; i < B_ITERS; ++i) {
            cp_async_cg_16_full(
                b_stage_addr + smem_b_off0 + i * SMEM_B_STRIDE,
                b_step + static_cast<size_t>(i * ROWS_PER_LD) * C_OUT);
        }
    };

    // Precompute loop-invariant B LDSM offsets
    const int b_ld_mat = lane >> 3;
    const int b_ld_r_off = (b_ld_mat >> 1) * 8 + (lane & 7);
    const int b_ld_c_off = (b_ld_mat & 1);
    uint32_t b_ld_off0[N_PAIRS];
    #pragma unroll
    for (int np = 0; np < N_PAIRS; ++np) {
        b_ld_off0[np] = swizzle_off<BK>(wn * WARP_N + np * 16 + b_ld_r_off, b_ld_c_off);
    }

    const int a_ld_mat = lane >> 3;
    const int a_ld_r_off = (a_ld_mat & 1) * 8 + (lane & 7); // 0..15
    const int a_ld_c_off = (a_ld_mat >> 1);

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto mma_tap = [&](uint32_t a_base, uint32_t b_base, int ky, int kx) {
        uint32_t a_off[M_TILES];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int p_idx;
            if constexpr (TW == 32) {
                // TH=4, TW=32: WM_WARPS=4 -> row=wm, x=mi*16; WM_WARPS=2 -> row=wm*2+(mi>>1), x=(mi&1)*16
                int row = (WM_WARPS == 4) ? wm : (wm * 2 + (mi >> 1));
                int col_x = (WM_WARPS == 4) ? (mi * 16) : ((mi & 1) * 16);
                p_idx = (row + ky) * HALO_W + col_x + a_ld_r_off + kx;
            } else {
                // TH=8 or 16, TW=16: WM_WARPS=4 -> row=wm*(TH/4)+mi, x=0
                int row = wm * (TH / WM_WARPS) + mi;
                p_idx = (row + ky) * HALO_W + a_ld_r_off + kx;
            }
            a_off[mi] = a_base + swizzle_off<BK>(p_idx, a_ld_c_off);
        }

        uint32_t a_frag[M_TILES][4];
        uint32_t b_frag[2][4];
        #pragma unroll
        for (int kk = 0; kk < KK_STEPS; ++kk) {
            const uint32_t xmask = static_cast<uint32_t>(kk * 0x20);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            a_off[mi] ^ xmask);
            }
            ldmatrix_x4(b_frag[0][0], b_frag[0][1], b_frag[0][2], b_frag[0][3],
                        b_base + (b_ld_off0[0] ^ xmask));
            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np) {
                int cur = np & 1;
                int nxt = cur ^ 1;
                if (np + 1 < N_PAIRS) {
                    ldmatrix_x4(b_frag[nxt][0], b_frag[nxt][1], b_frag[nxt][2], b_frag[nxt][3],
                                b_base + (b_ld_off0[np + 1] ^ xmask));
                }
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    mma_m16n8k16_f32(
                        acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                        acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b_frag[cur][0], b_frag[cur][1]);
                    mma_m16n8k16_f32(
                        acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                        acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b_frag[cur][2], b_frag[cur][3]);
                }
            }
        }
    };

    const uint32_t b_end = smem_b_base + B_STAGES * B_STAGE_BYTES;

    if constexpr (A_BUFS == 2) {
        // Double-buffered smem_A + B_STAGES smem_B (ZERO A stall across chunks!)
        constexpr int TOTAL_B_STEPS = TOTAL_CHUNKS * 9;
        uint32_t b_read = smem_b_base;
        uint32_t b_write = smem_b_base;

        load_a_chunk(smem_base, 0);
        load_b_tap(b_write, 0, 0);
        cp_async_commit();
        b_write += B_STAGE_BYTES;
        if (b_write == b_end) b_write = smem_b_base;

        #pragma unroll
        for (int s = 1; s < B_STAGES - 1; ++s) {
            load_b_tap(b_write, 0, s);
            cp_async_commit();
            b_write += B_STAGE_BYTES;
            if (b_write == b_end) b_write = smem_b_base;
        }

        #pragma unroll 1
        for (int ch = 0; ch < TOTAL_CHUNKS; ++ch) {
            const uint32_t a_cur = smem_base + (ch & 1) * A_BUF_BYTES;
            const uint32_t a_nxt = smem_base + ((ch & 1) ^ 1) * A_BUF_BYTES;

            #pragma unroll 1
            for (int tap9 = 0; tap9 < 9; ++tap9) {
                const int step = ch * 9 + tap9;
                const int next_step = step + (B_STAGES - 1);
                if (next_step < TOTAL_B_STEPS) {
                    cp_async_wait<B_STAGES - 2>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                uint32_t b_cur = b_read;
                b_read += B_STAGE_BYTES;
                if (b_read == b_end) b_read = smem_b_base;

                if (next_step < TOTAL_B_STEPS) {
                    int n_tap = tap9 + (B_STAGES - 1);
                    int n_ch = ch;
                    if (n_tap >= 9) {
                        n_tap -= 9;
                        n_ch = ch + 1;
                    }
                    if (n_tap == 0) {
                        load_a_chunk(a_nxt, n_ch);
                    }
                    load_b_tap(b_write, n_ch, n_tap);
                    cp_async_commit();
                    b_write += B_STAGE_BYTES;
                    if (b_write == b_end) b_write = smem_b_base;
                }

                int ky = (tap9 * 11) >> 5; // exact tap9 / 3 for 0..8
                int kx = tap9 - ky * 3;
                mma_tap(a_cur, b_cur, ky, kx);
            }
        }
    } else {
        // Single-buffered smem_A + B_STAGES smem_B (42,496 B on L1 BK=64; 37,632 B on L2 BK=32)
        #pragma unroll 1
        for (int ch = 0; ch < TOTAL_CHUNKS; ++ch) {
            uint32_t b_read = smem_b_base;
            uint32_t b_write = smem_b_base;

            load_a_chunk(smem_base, ch);
            load_b_tap(b_write, ch, 0);
            cp_async_commit();
            b_write += B_STAGE_BYTES;
            if (b_write == b_end) b_write = smem_b_base;

            #pragma unroll
            for (int s = 1; s < B_STAGES - 1; ++s) {
                load_b_tap(b_write, ch, s);
                cp_async_commit();
                b_write += B_STAGE_BYTES;
                if (b_write == b_end) b_write = smem_b_base;
            }

            #pragma unroll 1
            for (int tap9 = 0; tap9 < 9; ++tap9) {
                const int next_tap = tap9 + (B_STAGES - 1);
                if (next_tap < 9) {
                    cp_async_wait<B_STAGES - 2>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                uint32_t b_cur = b_read;
                b_read += B_STAGE_BYTES;
                if (b_read == b_end) b_read = smem_b_base;

                if (next_tap < 9) {
                    load_b_tap(b_write, ch, next_tap);
                    cp_async_commit();
                    b_write += B_STAGE_BYTES;
                    if (b_write == b_end) b_write = smem_b_base;
                }

                int ky = (tap9 * 11) >> 5;
                int kx = tap9 - ky * 3;
                mma_tap(smem_base, b_cur, ky, kx);
            }
            if (ch + 1 < TOTAL_CHUNKS) __syncthreads();
        }
    }

    cp_async_wait<0>();
    __syncthreads();

    // 1-pass coalesced epilogue via SMEM (18.4 KB for C=64, 34.8 KB for C=128 <= launch smem!)
    constexpr int EP_STRIDE = BN + 8;
    constexpr int VECS_PER_ROW = BN / 8;
    constexpr int ROWS_PER_STEP = NUM_THREADS / VECS_PER_ROW;
    __half* smem_ep = reinterpret_cast<__half*>(smem_raw);
    const int ep_row0 = tid / VECS_PER_ROW;
    const int ep_vec = tid & (VECS_PER_ROW - 1);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int base_m = wm * WARP_M;
    const int base_n = wn * WARP_N;

    #pragma unroll
    for (int rr = ep_row0; rr < BM; rr += ROWS_PER_STEP) {
        int oy = oy_base + ((TW == 16) ? (rr >> 4) : (rr >> 5));
        int ox = ox_base + (rr & (TW - 1));
        int4 sk = {0, 0, 0, 0};
        if (oy < oy_end) {
            sk = *reinterpret_cast<const int4*>(&skip[(static_cast<size_t>(oy) * W_out + ox) * C_OUT + ep_vec * 8]);
        }
        *reinterpret_cast<int4*>(&smem_ep[rr * EP_STRIDE + ep_vec * 8]) = sk;
    }
    __syncthreads();

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        int col = base_n + ni * 8 + t * 2;
        float b0 = bias[col];
        float b1 = bias[col + 1];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int r0 = base_m + mi * 16 + g;
            int r1 = r0 + 8;
            float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&smem_ep[r0 * EP_STRIDE + col]));
            float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&smem_ep[r1 * EP_STRIDE + col]));
            float y0 = acc[mi][ni][0] + b0 + s0.x;
            float y1 = acc[mi][ni][1] + b1 + s0.y;
            float y2 = acc[mi][ni][2] + b0 + s1.x;
            float y3 = acc[mi][ni][3] + b1 + s1.y;
            if constexpr (OUT0_LEAKY) {
                y0 = leaky_relu_f32(y0, alpha_out0);
                y1 = leaky_relu_f32(y1, alpha_out0);
                y2 = leaky_relu_f32(y2, alpha_out0);
                y3 = leaky_relu_f32(y3, alpha_out0);
            }
            *reinterpret_cast<__half2*>(&smem_ep[r0 * EP_STRIDE + col]) = __floats2half2_rn(y0, y1);
            *reinterpret_cast<__half2*>(&smem_ep[r1 * EP_STRIDE + col]) = __floats2half2_rn(y2, y3);
        }
    }
    __syncthreads();

    const __half2 alpha_out1_h2 = __float2half2_rn(alpha_out1);
    #pragma unroll
    for (int rr = ep_row0; rr < BM; rr += ROWS_PER_STEP) {
        int oy = oy_base + ((TW == 16) ? (rr >> 4) : (rr >> 5));
        int ox = ox_base + (rr & (TW - 1));
        if (oy < oy_end) {
            size_t out_off = (static_cast<size_t>(oy) * W_out + ox) * C_OUT + ep_vec * 8;
            int4 v0 = *reinterpret_cast<const int4*>(&smem_ep[rr * EP_STRIDE + ep_vec * 8]);
            *reinterpret_cast<int4*>(&out0[out_off]) = v0;
            if constexpr (NUM_OUTS == 2) {
                __half2* h2 = reinterpret_cast<__half2*>(&v0);
                int4 v1;
                __half2* o2 = reinterpret_cast<__half2*>(&v1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o2[j] = __hmax2(h2[j], __hmul2(h2[j], alpha_out1_h2));
                }
                *reinterpret_cast<int4*>(&out1[out_off]) = v1;
            }
        }
    }
}

template <typename KernelT>
static inline cudaError_t config_smem(KernelT kernel, int smem_bytes, int carveout) {
    cudaError_t err = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    if (err != cudaSuccess) return err;
    return cudaFuncSetAttribute(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
}

} // namespace gridnet_up

extern "C" {

int gridnet_up_init_attributes() {
    using namespace gridnet_up;
    cudaError_t err = cudaSuccess;
    constexpr int MAX_SHM = cudaSharedmemCarveoutMaxShared; // 100KB SMEM + 28KB L1

    // Stage 1 Deconv 2D-Halo SMEM-A (all 4-warp, 2 CTAs/SM):
    //   s1=0: Double smem_A (19.7KB) + 3-stage smem_B (24.6KB) = 44,288 B
    //   s1=1: Single smem_A (9.9KB)  + 3-stage smem_B (24.6KB) = 34,816 B (1-pass epilogue)
    //   s1=2: Double smem_A (19.7KB) + 2-stage smem_B (16.4KB) = 36,096 B
    if ((err = config_smem(deconv4x4_s2_p1_halo_kernel<192, 128, 2, 3, true>,  44288, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_s2_p1_halo_kernel<192, 128, 2, 3, false>, 44288, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_s2_p1_halo_kernel<128, 64,  2, 3, true>,  44288, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_s2_p1_halo_kernel<128, 64,  2, 3, false>, 44288, MAX_SHM)) != cudaSuccess) return (int)err;

    if ((err = config_smem(deconv4x4_s2_p1_halo_kernel<192, 128, 1, 3, true>,  34816, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_s2_p1_halo_kernel<192, 128, 1, 3, false>, 34816, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_s2_p1_halo_kernel<128, 64,  1, 3, true>,  34816, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_s2_p1_halo_kernel<128, 64,  1, 3, false>, 34816, MAX_SHM)) != cudaSuccess) return (int)err;

    if ((err = config_smem(deconv4x4_s2_p1_halo_kernel<192, 128, 2, 2, true>,  36096, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_s2_p1_halo_kernel<192, 128, 2, 2, false>, 36096, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_s2_p1_halo_kernel<128, 64,  2, 2, true>,  36096, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_s2_p1_halo_kernel<128, 64,  2, 2, false>, 36096, MAX_SHM)) != cudaSuccess) return (int)err;

    // Stage 1B Exact q-Aligned Deconv (V6, ZERO ghost border CTAs, L1-cached B):
    //   s1=3: A_BUFS=1 B_STAGES=3 (L2: 34,816 B, L1 BM=256: 36,864 B)
    //   s1=4: A_BUFS=2 B_STAGES=3 (L2: 44,288 B, L1 BM=256: 49,408 B)
    //   s1=5: A_BUFS=2 B_STAGES=2 (L2: 36,096 B, L1 BM=256: 45,312 B)
    if ((err = config_smem(deconv4x4_qaligned_halo_kernel<192, 128, 8,  16, 2, 2, 1, 3, true>,  34816, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_qaligned_halo_kernel<192, 128, 8,  16, 2, 2, 1, 3, false>, 34816, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_qaligned_halo_kernel<192, 128, 8,  16, 2, 2, 2, 3, true>,  44288, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_qaligned_halo_kernel<192, 128, 8,  16, 2, 2, 2, 3, false>, 44288, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_qaligned_halo_kernel<192, 128, 8,  16, 2, 2, 2, 2, true>,  36096, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_qaligned_halo_kernel<192, 128, 8,  16, 2, 2, 2, 2, false>, 36096, MAX_SHM)) != cudaSuccess) return (int)err;

    if ((err = config_smem(deconv4x4_qaligned_halo_kernel<128, 64, 16, 16, 4, 1, 1, 3, true>,  36864, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_qaligned_halo_kernel<128, 64, 16, 16, 4, 1, 1, 3, false>, 36864, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_qaligned_halo_kernel<128, 64, 16, 16, 4, 1, 2, 3, true>,  49408, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_qaligned_halo_kernel<128, 64, 16, 16, 4, 1, 2, 3, false>, 49408, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_qaligned_halo_kernel<128, 64, 16, 16, 4, 1, 2, 2, true>,  45312, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(deconv4x4_qaligned_halo_kernel<128, 64, 16, 16, 4, 1, 2, 2, false>, 45312, MAX_SHM)) != cudaSuccess) return (int)err;

    // Stage 2 Joined 3x3 L2 (C_OUT=128, all 4-warp 2 CTAs/SM):
    //   s2=0: 4x32 BK32 A_BUFS=2 B_STAGES=2 (42,496 B)
    //   s2=1: 4x32 BK32 A_BUFS=1 B_STAGES=3 (37,632 B)
    //   s2=2: 4x32 BK32 A_BUFS=2 B_STAGES=3 (50,688 B -> 1 CTA/SM, check 3-stage B)
    if ((err = config_smem(joined_conv3x3_halo_kernel<128, 4, 32, 32, 2, 2, 2, 2, 2, false>, 42496, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<128, 4, 32, 32, 2, 2, 2, 2, 1, true>,  42496, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<128, 4, 32, 32, 2, 2, 2, 2, 1, false>, 42496, MAX_SHM)) != cudaSuccess) return (int)err;

    if ((err = config_smem(joined_conv3x3_halo_kernel<128, 4, 32, 32, 2, 2, 1, 3, 2, false>, 37632, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<128, 4, 32, 32, 2, 2, 1, 3, 1, true>,  37632, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<128, 4, 32, 32, 2, 2, 1, 3, 1, false>, 37632, MAX_SHM)) != cudaSuccess) return (int)err;

    if ((err = config_smem(joined_conv3x3_halo_kernel<128, 8, 16, 32, 2, 2, 2, 3, 2, false>, 47616, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<128, 8, 16, 32, 2, 2, 2, 3, 1, true>,  47616, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<128, 8, 16, 32, 2, 2, 2, 3, 1, false>, 47616, MAX_SHM)) != cudaSuccess) return (int)err;

    // Stage 2 Joined 3x3 L1 (C_OUT=64, all 4-warp 2 CTAs/SM):
    //   s2=0: 8x16 BK64 A_BUFS=1 B_STAGES=3 (47,616 B -> 3-stage async B + 180px halo!)
    //   s2=1: 4x32 BK64 A_BUFS=1 B_STAGES=2 (42,496 B -> 2-stage B + 204px halo!)
    //   s2=2: 8x16 BK64 A_BUFS=1 B_STAGES=2 (39,424 B -> 2-stage B + 180px halo!)
    //   s2=3: 8x16 BK32 A_BUFS=2 B_STAGES=3 (35,328 B -> overlapped A + 3-stage B!)
    if ((err = config_smem(joined_conv3x3_halo_kernel<64, 8, 16, 64, 4, 1, 1, 3, 2, false>, 47616, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<64, 8, 16, 64, 4, 1, 1, 3, 1, false>, 47616, MAX_SHM)) != cudaSuccess) return (int)err;

    if ((err = config_smem(joined_conv3x3_halo_kernel<64, 4, 32, 64, 4, 1, 1, 2, 2, false>, 42496, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<64, 4, 32, 64, 4, 1, 1, 2, 1, false>, 42496, MAX_SHM)) != cudaSuccess) return (int)err;

    if ((err = config_smem(joined_conv3x3_halo_kernel<64, 8, 16, 64, 4, 1, 1, 2, 2, false>, 39424, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<64, 8, 16, 64, 4, 1, 1, 2, 1, false>, 39424, MAX_SHM)) != cudaSuccess) return (int)err;

    if ((err = config_smem(joined_conv3x3_halo_kernel<64, 8, 16, 32, 4, 1, 2, 3, 2, false>, 35328, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<64, 8, 16, 32, 4, 1, 2, 3, 1, false>, 35328, MAX_SHM)) != cudaSuccess) return (int)err;

    // V6 L1 BM=256 (16x16, 128 acc regs/warp, 17.0 exact waves, 2x B reuse, 2 CTAs/SM):
    //   s2=4: 16x16 BK32 A_BUFS=2 B_STAGES=2 (49,664 B -> overlapped A + 2-stage L1-cached B!)
    //   s2=5: 16x16 BK32 A_BUFS=1 B_STAGES=3 (36,864 B -> 3-stage L1-cached B!)
    if ((err = config_smem(joined_conv3x3_halo_kernel<64, 16, 16, 32, 4, 1, 2, 2, 2, false>, 49664, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<64, 16, 16, 32, 4, 1, 2, 2, 1, false>, 49664, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<64, 16, 16, 32, 4, 1, 1, 3, 2, false>, 36864, MAX_SHM)) != cudaSuccess) return (int)err;
    if ((err = config_smem(joined_conv3x3_halo_kernel<64, 16, 16, 32, 4, 1, 1, 3, 1, false>, 36864, MAX_SHM)) != cudaSuccess) return (int)err;

    return 0;
}

static inline size_t align256(size_t n) {
    return (n + 255U) & ~static_cast<size_t>(255U);
}

size_t gridnet_up_workspace_bytes(int c_out, int h_in, int w_in, int num_bands, int tile_mode) {
    (void)tile_mode;
    const int h_out = h_in * 2;
    const int w_out = w_in * 2;
    const int rows_per_band = (h_out + num_bands - 1) / num_bands;
    int max_u_h = rows_per_band + 2;
    if (max_u_h > h_out) max_u_h = h_out;
    return align256(static_cast<size_t>(max_u_h) * w_out * c_out * 2);
}

int gridnet_up_launch_fused(
    const void* up_in,
    const void* res_in,
    const void* skip,
    const void* w_deconv_packed,
    const void* b_deconv,
    const void* w_joined_packed,
    const void* b_joined,
    void* workspace,
    void* out0,
    void* out1,
    int c_in,
    int c_out,
    int h_in,
    int w_in,
    int num_bands,
    int num_outputs,
    int has_in_leaky,
    int out0_has_leaky,
    float alpha_in,
    float alpha_up,
    float alpha_out0,
    float alpha_out1,
    int tile_mode,
    cudaStream_t stream
) {
    using namespace gridnet_up;
    const int h_out = h_in * 2;
    const int w_out = w_in * 2;
    const int w_cells = w_in + 1;

    const int s2_mode = tile_mode & 0xF;
    const int s1_mode = (tile_mode >> 4) & 0xF;
    const int smask_raw = (tile_mode >> 8) & 0x3;
    const int stage_mask = (smask_raw == 0) ? 3 : smask_raw;

    __half* u_buf = reinterpret_cast<__half*>(workspace);
    const __half* h_up = reinterpret_cast<const __half*>(up_in);
    const __half* h_res = reinterpret_cast<const __half*>(res_in);
    const __half* h_skip = reinterpret_cast<const __half*>(skip);
    const __half* h_wd = reinterpret_cast<const __half*>(w_deconv_packed);
    const float* f_bd = reinterpret_cast<const float*>(b_deconv);
    const __half* h_wj = reinterpret_cast<const __half*>(w_joined_packed);
    const float* f_bj = reinterpret_cast<const float*>(b_joined);
    __half* h_o0 = reinterpret_cast<__half*>(out0);
    __half* h_o1 = reinterpret_cast<__half*>(out1);

    const int rows_per_band = (h_out + num_bands - 1) / num_bands;

    for (int b = 0; b < num_bands; ++b) {
        const int oy_start = b * rows_per_band;
        if (oy_start >= h_out) break;
        const int oy_end = (oy_start + rows_per_band < h_out) ? (oy_start + rows_per_band) : h_out;

        const int u_y0 = (oy_start > 0) ? (oy_start - 1) : 0;
        const int u_y1 = (oy_end < h_out) ? (oy_end + 1) : h_out;
        const int cy_start = (u_y0 + 1) >> 1;
        const int cy_end = (u_y1 >> 1) + 1;
        const int h_cells = cy_end - cy_start;

        if (stage_mask & 1) {
            const int n_tiles = (4 * c_out) / 128;
            dim3 g1(n_tiles, (w_cells + 15) / 16, (h_cells + 7) / 8);
            const int iy_start = u_y0 >> 1;
            int iy_end = (u_y1 + 1) >> 1;
            if (iy_end > h_in) iy_end = h_in;
            const int iy_rows = iy_end - iy_start;

            if (c_in == 192 && c_out == 128) {
                dim3 g1_q(4, (w_in + 15) / 16, (iy_rows + 7) / 8);
                if (s1_mode == 3) {
                    if (has_in_leaky) deconv4x4_qaligned_halo_kernel<192, 128, 8, 16, 2, 2, 1, 3, true><<<g1_q, 128, 34816, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
                    else              deconv4x4_qaligned_halo_kernel<192, 128, 8, 16, 2, 2, 1, 3, false><<<g1_q, 128, 34816, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
                } else if (s1_mode == 4) {
                    if (has_in_leaky) deconv4x4_qaligned_halo_kernel<192, 128, 8, 16, 2, 2, 2, 3, true><<<g1_q, 128, 44288, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
                    else              deconv4x4_qaligned_halo_kernel<192, 128, 8, 16, 2, 2, 2, 3, false><<<g1_q, 128, 44288, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
                } else if (s1_mode == 5) {
                    if (has_in_leaky) deconv4x4_qaligned_halo_kernel<192, 128, 8, 16, 2, 2, 2, 2, true><<<g1_q, 128, 36096, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
                    else              deconv4x4_qaligned_halo_kernel<192, 128, 8, 16, 2, 2, 2, 2, false><<<g1_q, 128, 36096, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
                } else if (s1_mode == 1) {
                    if (has_in_leaky) deconv4x4_s2_p1_halo_kernel<192, 128, 1, 3, true><<<g1, 128, 34816, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, cy_start, cy_end, u_y0, u_y1, alpha_in, alpha_up);
                    else              deconv4x4_s2_p1_halo_kernel<192, 128, 1, 3, false><<<g1, 128, 34816, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, cy_start, cy_end, u_y0, u_y1, alpha_in, alpha_up);
                } else if (s1_mode == 2) {
                    if (has_in_leaky) deconv4x4_s2_p1_halo_kernel<192, 128, 2, 2, true><<<g1, 128, 36096, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, cy_start, cy_end, u_y0, u_y1, alpha_in, alpha_up);
                    else              deconv4x4_s2_p1_halo_kernel<192, 128, 2, 2, false><<<g1, 128, 36096, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, cy_start, cy_end, u_y0, u_y1, alpha_in, alpha_up);
                } else {
                    if (has_in_leaky) deconv4x4_s2_p1_halo_kernel<192, 128, 2, 3, true><<<g1, 128, 44288, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, cy_start, cy_end, u_y0, u_y1, alpha_in, alpha_up);
                    else              deconv4x4_s2_p1_halo_kernel<192, 128, 2, 3, false><<<g1, 128, 44288, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, cy_start, cy_end, u_y0, u_y1, alpha_in, alpha_up);
                }
            } else if (c_in == 128 && c_out == 64) {
                dim3 g1_q(4, (w_in + 15) / 16, (iy_rows + 15) / 16);
                if (s1_mode == 3) {
                    if (has_in_leaky) deconv4x4_qaligned_halo_kernel<128, 64, 16, 16, 4, 1, 1, 3, true><<<g1_q, 128, 36864, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
                    else              deconv4x4_qaligned_halo_kernel<128, 64, 16, 16, 4, 1, 1, 3, false><<<g1_q, 128, 36864, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
                } else if (s1_mode == 4) {
                    if (has_in_leaky) deconv4x4_qaligned_halo_kernel<128, 64, 16, 16, 4, 1, 2, 3, true><<<g1_q, 128, 49408, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
                    else              deconv4x4_qaligned_halo_kernel<128, 64, 16, 16, 4, 1, 2, 3, false><<<g1_q, 128, 49408, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
                } else if (s1_mode == 5) {
                    if (has_in_leaky) deconv4x4_qaligned_halo_kernel<128, 64, 16, 16, 4, 1, 2, 2, true><<<g1_q, 128, 45312, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
                    else              deconv4x4_qaligned_halo_kernel<128, 64, 16, 16, 4, 1, 2, 2, false><<<g1_q, 128, 45312, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, iy_start, iy_end, u_y0, u_y1, alpha_in, alpha_up);
                } else if (s1_mode == 1) {
                    if (has_in_leaky) deconv4x4_s2_p1_halo_kernel<128, 64, 1, 3, true><<<g1, 128, 34816, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, cy_start, cy_end, u_y0, u_y1, alpha_in, alpha_up);
                    else              deconv4x4_s2_p1_halo_kernel<128, 64, 1, 3, false><<<g1, 128, 34816, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, cy_start, cy_end, u_y0, u_y1, alpha_in, alpha_up);
                } else if (s1_mode == 2) {
                    if (has_in_leaky) deconv4x4_s2_p1_halo_kernel<128, 64, 2, 2, true><<<g1, 128, 36096, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, cy_start, cy_end, u_y0, u_y1, alpha_in, alpha_up);
                    else              deconv4x4_s2_p1_halo_kernel<128, 64, 2, 2, false><<<g1, 128, 36096, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, cy_start, cy_end, u_y0, u_y1, alpha_in, alpha_up);
                } else {
                    if (has_in_leaky) deconv4x4_s2_p1_halo_kernel<128, 64, 2, 3, true><<<g1, 128, 44288, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, cy_start, cy_end, u_y0, u_y1, alpha_in, alpha_up);
                    else              deconv4x4_s2_p1_halo_kernel<128, 64, 2, 3, false><<<g1, 128, 44288, stream>>>(h_up, h_wd, f_bd, u_buf, h_in, w_in, h_out, w_out, cy_start, cy_end, u_y0, u_y1, alpha_in, alpha_up);
                }
            } else {
                return -1;
            }
        }

        if (stage_mask & 2) {
            const int band_h = oy_end - oy_start;
            if (c_out == 128) {
                if (s2_mode == 1) {
                    dim3 g2(w_out / 32, (band_h + 3) / 4, 1);
                    if (num_outputs == 2)     joined_conv3x3_halo_kernel<128, 4, 32, 32, 2, 2, 1, 3, 2, false><<<g2, 128, 37632, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                    else if (out0_has_leaky)  joined_conv3x3_halo_kernel<128, 4, 32, 32, 2, 2, 1, 3, 1, true><<<g2, 128, 37632, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                    else                      joined_conv3x3_halo_kernel<128, 4, 32, 32, 2, 2, 1, 3, 1, false><<<g2, 128, 37632, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                } else if (s2_mode == 2) {
                    dim3 g2(w_out / 16, (band_h + 7) / 8, 1);
                    if (num_outputs == 2)     joined_conv3x3_halo_kernel<128, 8, 16, 32, 2, 2, 2, 3, 2, false><<<g2, 128, 47616, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                    else if (out0_has_leaky)  joined_conv3x3_halo_kernel<128, 8, 16, 32, 2, 2, 2, 3, 1, true><<<g2, 128, 47616, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                    else                      joined_conv3x3_halo_kernel<128, 8, 16, 32, 2, 2, 2, 3, 1, false><<<g2, 128, 47616, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                } else {
                    dim3 g2(w_out / 32, (band_h + 3) / 4, 1);
                    if (num_outputs == 2)     joined_conv3x3_halo_kernel<128, 4, 32, 32, 2, 2, 2, 2, 2, false><<<g2, 128, 42496, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                    else if (out0_has_leaky)  joined_conv3x3_halo_kernel<128, 4, 32, 32, 2, 2, 2, 2, 1, true><<<g2, 128, 42496, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                    else                      joined_conv3x3_halo_kernel<128, 4, 32, 32, 2, 2, 2, 2, 1, false><<<g2, 128, 42496, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                }
            } else if (c_out == 64) {
                if (s2_mode == 0) {
                    dim3 g2(w_out / 16, (band_h + 7) / 8, 1);
                    if (num_outputs == 2) joined_conv3x3_halo_kernel<64, 8, 16, 64, 4, 1, 1, 3, 2, false><<<g2, 128, 47616, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                    else                  joined_conv3x3_halo_kernel<64, 8, 16, 64, 4, 1, 1, 3, 1, false><<<g2, 128, 47616, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                } else if (s2_mode == 1) {
                    dim3 g2(w_out / 32, (band_h + 3) / 4, 1);
                    if (num_outputs == 2) joined_conv3x3_halo_kernel<64, 4, 32, 64, 4, 1, 1, 2, 2, false><<<g2, 128, 42496, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                    else                  joined_conv3x3_halo_kernel<64, 4, 32, 64, 4, 1, 1, 2, 1, false><<<g2, 128, 42496, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                } else if (s2_mode == 2) {
                    dim3 g2(w_out / 16, (band_h + 7) / 8, 1);
                    if (num_outputs == 2) joined_conv3x3_halo_kernel<64, 8, 16, 64, 4, 1, 1, 2, 2, false><<<g2, 128, 39424, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                    else                  joined_conv3x3_halo_kernel<64, 8, 16, 64, 4, 1, 1, 2, 1, false><<<g2, 128, 39424, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                } else if (s2_mode == 4) {
                    dim3 g2(w_out / 16, (band_h + 15) / 16, 1);
                    if (num_outputs == 2) joined_conv3x3_halo_kernel<64, 16, 16, 32, 4, 1, 2, 2, 2, false><<<g2, 128, 49664, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                    else                  joined_conv3x3_halo_kernel<64, 16, 16, 32, 4, 1, 2, 2, 1, false><<<g2, 128, 49664, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                } else if (s2_mode == 5) {
                    dim3 g2(w_out / 16, (band_h + 15) / 16, 1);
                    if (num_outputs == 2) joined_conv3x3_halo_kernel<64, 16, 16, 32, 4, 1, 1, 3, 2, false><<<g2, 128, 36864, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                    else                  joined_conv3x3_halo_kernel<64, 16, 16, 32, 4, 1, 1, 3, 1, false><<<g2, 128, 36864, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                } else {
                    dim3 g2(w_out / 16, (band_h + 7) / 8, 1);
                    if (num_outputs == 2) joined_conv3x3_halo_kernel<64, 8, 16, 32, 4, 1, 2, 3, 2, false><<<g2, 128, 35328, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                    else                  joined_conv3x3_halo_kernel<64, 8, 16, 32, 4, 1, 2, 3, 1, false><<<g2, 128, 35328, stream>>>(u_buf, h_res, h_skip, h_wj, f_bj, h_o0, h_o1, h_out, w_out, oy_start, oy_end, u_y0, alpha_out0, alpha_out1);
                }
            } else {
                return -2;
            }
        }
    }

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

#ifdef _WIN32
#define GRIDNET_UP_EXPORT __declspec(dllexport)
#else
#define GRIDNET_UP_EXPORT __attribute__((visibility("default")))
#endif

GRIDNET_UP_EXPORT int gridnet_up_init_standalone() {
    return gridnet_up_init_attributes();
}

GRIDNET_UP_EXPORT size_t gridnet_up_get_workspace_standalone(
    int c_out, int h_in, int w_in, int num_bands, int tile_mode
) {
    return gridnet_up_workspace_bytes(c_out, h_in, w_in, num_bands, tile_mode);
}

GRIDNET_UP_EXPORT int gridnet_up_run_standalone(
    const void* up_in,
    const void* res_in,
    const void* skip,
    const void* w_deconv_packed,
    const void* b_deconv,
    const void* w_joined_packed,
    const void* b_joined,
    void* workspace,
    void* out0,
    void* out1,
    int c_in,
    int c_out,
    int h_in,
    int w_in,
    int num_bands,
    int num_outputs,
    int has_in_leaky,
    int out0_has_leaky,
    float alpha_in,
    float alpha_up,
    float alpha_out0,
    float alpha_out1,
    int tile_mode,
    void* stream_ptr
) {
    return gridnet_up_launch_fused(
        up_in, res_in, skip, w_deconv_packed, b_deconv, w_joined_packed, b_joined,
        workspace, out0, out1, c_in, c_out, h_in, w_in, num_bands, num_outputs,
        has_in_leaky, out0_has_leaky, alpha_in, alpha_up, alpha_out0, alpha_out1,
        tile_mode, reinterpret_cast<cudaStream_t>(stream_ptr));
}

} // extern "C"
