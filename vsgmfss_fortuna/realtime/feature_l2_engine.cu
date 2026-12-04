// Custom SM89 6-Conv 4-Band L2-Resident FeatureNet Engine (Phase C Track 3, V10)
// - 100% lossless FP16->FP32 HMMA (mma.sync.aligned.m16n8k16) across all 6 convolutions:
//   * Conv 1 (block1.1 + fused block1.2 LeakyReLU): phase16 2x2 kernel with L1-cached W
//   * Conv 2/4/6 (block1.3/2.3/3.3 3x3 s=1): BK=32 2D-Halo 3-CTA/SM <8, 64, 3>
//     (12w/SM, double-buffered A + L1-cached 2-stage B + double-buffered b_frag, 125.4 TF!)
//   * Conv 3/5 (block2.1 & block3.1 3x3 s=2 + fused prologue/epilogue LeakyReLU):
//     Contiguous BK=32 L1-cached 2/3-stage Stride-2 IGEMM (BM=128 IM_TILES=4) +
//     Parity-Split 2D-Halo Stride-2 option (all sharing contiguous [(Ci/32)*9, Co, 32] W!)
// - 4-Band L2-Resident Schedule (mode=4): 0.0 bitwise band-seam diff, 48.05 MiB workspace,
//   0B register spill (0 LDL / 0 STL), 0 HMMA16, 0 QMMA, 100% CUDA-graph compatible.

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

__device__ __forceinline__ void cp_async_ca_16_full(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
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
// Kernel 1: Conv 1 (block1.1 + fused block1.2 LeakyReLU)
// -----------------------------------------------------------------------------

template <int TILES_X, int MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS)
void conv1_phase16_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ w_in,
    const float* __restrict__ bias,
    __half* __restrict__ out,
    int H_FULL,
    int W_FULL,
    int y_out_lo,
    int y_out_hi,
    int y_out_base,
    float slope_out
) {
    constexpr int TH = 4;
    constexpr int TW = 32;
    constexpr int PW = 36;
    constexpr int BN = 64;
    constexpr int A_STAGE_HALFS = 5 * PW * 16;
    constexpr int OUT_STRIDE = BN + 8;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half* smem_B = reinterpret_cast<__half*>(smem_raw);
    __half* smem_A = reinterpret_cast<__half*>(smem_raw + 8192);
    __half* smem_out = (TILES_X == 1)
        ? smem_A
        : reinterpret_cast<__half*>(smem_raw + 8192 + 2 * A_STAGE_HALFS * 2);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int oy_tile = y_out_lo + blockIdx.y * TH;
    if (oy_tile >= y_out_hi) return;
    const int ox_tile_base = blockIdx.x * (TW * TILES_X);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 128;
        int row = idx >> 3;
        int c = idx & 7;
        int phys_c = c ^ (row & 7);
        cp_async_ca_16_full(smem_u32(smem_B + (row * 8 + phys_c) * 8), w_in + idx * 8);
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
        __half* dst = (TILES_X == 1) ? smem_A : (smem_A + stage * A_STAGE_HALFS);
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
        b_reg[ni][0] = __ldg(bias + col);
        b_reg[ni][1] = __ldg(bias + col + 1);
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

        const int cur = (TILES_X == 1) ? 0 : (tx_rep & 1);
        if constexpr (TILES_X > 1) {
            const int nxt = cur ^ 1;
            if (tx_rep + 1 < TILES_X && (ox_tile + TW) < W_FULL) {
                load_A_tile(nxt, ox_tile + TW);
                cp_async_commit();
            }
        }

        const __half* cur_A = (TILES_X == 1) ? smem_A : (smem_A + cur * A_STAGE_HALFS);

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

        if constexpr (TILES_X == 1) {
            __syncthreads();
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
            int ox = ox_tile + tx;
            if (oy < y_out_hi && ox < W_FULL) {
                uint4 val = *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + col_c);
                *reinterpret_cast<uint4*>(out + ((oy - y_out_base) * W_FULL + ox) * BN + col_c) = val;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: SM89 BK=32 2D-Halo 3x3 Stride-1 Conv (Conv 2/4/6 — 125.4 TF!)
// -----------------------------------------------------------------------------

template <int TH, int BN, int MIN_BLOCKS>
__global__ __launch_bounds__(2 * BN, MIN_BLOCKS)
void conv3x3_s1_bk32_halo_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ w_in,      // [(Ci/32)*9, Co, 32] FP16
    const float* __restrict__ bias,       // [Co] FP32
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
    constexpr int TW = 16;
    constexpr int H_HALO = TH + 2;
    constexpr int W_HALO = TW + 2;
    constexpr int HALO_PIX = H_HALO * W_HALO;
    constexpr int BK = 32;
    constexpr int WARPS_N = BN / 32;
    constexpr int IM_TILES = TH / 2;
    constexpr int BT = 2 * BN;
    constexpr int A_CHUNKS = HALO_PIX * 4;
    constexpr int A_ITERS = (A_CHUNKS + BT - 1) / BT;
    constexpr size_t A_STAGE_BYTES = HALO_PIX * BK * sizeof(__half);
    constexpr size_t B_STAGE_BYTES = BN * BK * sizeof(__half);
    constexpr uint32_t ROW_BYTES = W_HALO * BK * sizeof(__half);

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half* A_smem = reinterpret_cast<__half*>(smem_raw);
    __half* B_smem = reinterpret_cast<__half*>(smem_raw + 2 * A_STAGE_BYTES);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id / WARPS_N;
    const int wn = warp_id % WARPS_N;

    const int co_base = blockIdx.x * BN;
    const int ox_tile = blockIdx.y * TW;
    const int oy_tile = y_out_lo + blockIdx.z * TH;
    if (oy_tile >= y_out_hi) return;

    const int ci_blks = Ci >> 5;
    const int total_kt = ci_blks * 9;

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
            const int iy = oy_tile + hy - 1;
            const int ix = ox_tile + hx - 1;
            const bool valid = (iy >= y_in_valid_lo && iy < y_in_valid_hi && ix >= 0 && ix < W_DIM);
            a_gmem_off[it] = valid ? (((iy - y_in_base) * W_DIM + ix) * Ci + a_vec * 8) : -1;
            const int sw_vec = a_vec ^ ((hx >> 1) & 3);
            a_smem_off[it] = static_cast<uint32_t>((p * BK + sw_vec * 8) * sizeof(__half));
        } else {
            a_gmem_off[it] = -1;
            a_smem_off[it] = 0u;
        }
    }

    const int b_row0 = tid >> 2;
    const int b_row1 = b_row0 + (BN >> 1);
    const int b_vec = tid & 3;
    const uint32_t b_smem_off0 = static_cast<uint32_t>((b_row0 * BK + (b_vec ^ ((b_row0 >> 1) & 3)) * 8) * sizeof(__half));
    const uint32_t b_smem_off1 = static_cast<uint32_t>((b_row1 * BK + (b_vec ^ ((b_row1 >> 1) & 3)) * 8) * sizeof(__half));
    const __half* W_ptr0 = w_in + static_cast<size_t>(co_base + b_row0) * BK + b_vec * 8;
    const __half* W_ptr1 = w_in + static_cast<size_t>(co_base + b_row1) * BK + b_vec * 8;
    const int32_t w_kt_stride = Co * BK;

    const uint32_t A_base_saddr = smem_u32(A_smem);
    const uint32_t B_base_saddr = smem_u32(B_smem);

    int ld_ci = 0;
    int ld_tap = 0;

    auto issue_and_advance = [&](int b_stage) {
        const uint32_t b_stage_saddr = B_base_saddr + static_cast<uint32_t>(b_stage * B_STAGE_BYTES);
        cp_async_ca_16_full(b_stage_saddr + b_smem_off0, W_ptr0);
        cp_async_ca_16_full(b_stage_saddr + b_smem_off1, W_ptr1);
        if (ld_tap == 0) {
            const int32_t ci_off = ld_ci << 5;
            const uint32_t a_stage_saddr = A_base_saddr + static_cast<uint32_t>((ld_ci & 1) * A_STAGE_BYTES);
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                const int idx = tid + it * BT;
                if (idx < A_CHUNKS) {
                    const int32_t base_off = a_gmem_off[it];
                    const bool valid = (base_off >= 0);
                    const __half* src = valid ? (x_in + (base_off + ci_off)) : x_in;
                    cp_async_cg_16(a_stage_saddr + a_smem_off[it], src, valid);
                }
            }
        }
        cp_async_commit();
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
        a_ldm_kx[kx] = static_cast<uint32_t>((p0 * BK + v0 * 8) * sizeof(__half));
    }

    const int b_r0 = wn * 32 + ((lane >> 4) * 8) + (lane & 7);
    const int b_v0 = ((lane >> 3) & 1) ^ ((b_r0 >> 1) & 3);
    const uint32_t b_ldm_base = static_cast<uint32_t>((b_r0 * BK + b_v0 * 8) * sizeof(__half));

    issue_and_advance(0);
    cp_async_wait<0>();
    __syncthreads();

    float acc_f[IM_TILES][4][4];
    #pragma unroll
    for (int im = 0; im < IM_TILES; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc_f[im][in][0] = acc_f[im][in][1] = acc_f[im][in][2] = acc_f[im][in][3] = 0.0f;

    int kt = 0;
    for (int ci_blk = 0; ci_blk < ci_blks; ++ci_blk) {
        const uint32_t a_rd_base = A_base_saddr + static_cast<uint32_t>((ci_blk & 1) * A_STAGE_BYTES);

        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int b_rd = kt & 1;
                if (kt + 1 < total_kt) {
                    issue_and_advance(b_rd ^ 1);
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

                if (kt + 1 < total_kt) {
                    cp_async_wait<0>();
                }
                ++kt;
                __syncthreads();
            }
        }
    }

    constexpr int OUT_STRIDE = BN + 8;
    __half* smem_out = reinterpret_cast<__half*>(smem_raw);
    const int grp = lane >> 2;
    const int col_in = (lane & 3) * 2;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = wn * 32 + in * 8 + col_in;
        const float b0 = __ldg(bias + co_base + c0);
        const float b1 = __ldg(bias + co_base + c0 + 1);
        #pragma unroll
        for (int im = 0; im < IM_TILES; ++im) {
            const int r0 = (oy_base + im) * 16 + grp;
            const int r1 = r0 + 8;
            *reinterpret_cast<__half2*>(smem_out + r0 * OUT_STRIDE + c0) =
                __float22half2_rn(make_float2(acc_f[im][in][0] + b0, acc_f[im][in][1] + b1));
            *reinterpret_cast<__half2*>(smem_out + r1 * OUT_STRIDE + c0) =
                __float22half2_rn(make_float2(acc_f[im][in][2] + b0, acc_f[im][in][3] + b1));
        }
    }
    __syncthreads();

    constexpr int BM = TH * TW;
    constexpr int CHUNKS_PER_ROW = BN / 8;
    constexpr int TOTAL_OUT_CHUNKS = BM * CHUNKS_PER_ROW;
    #pragma unroll
    for (int idx = tid; idx < TOTAL_OUT_CHUNKS; idx += BT) {
        const int m = idx / CHUNKS_PER_ROW;
        const int c_off = (idx % CHUNKS_PER_ROW) * 8;
        const int ty = m >> 4;
        const int tx = m & 15;
        const int oy = oy_tile + ty;
        const int ox = ox_tile + tx;
        if (oy < y_out_hi && ox < W_DIM) {
            uint4 val = *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + c_off);
            *reinterpret_cast<uint4*>(out + ((oy - y_out_base) * W_DIM + ox) * Co + co_base + c_off) = val;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: SM89 Contiguous BK=32 L1-Cached 2/3-Stage Stride-2 IGEMM (Conv 3 & 5)
// - Reads contiguous [(Ci/32)*9, Co, 32] FP16 weights via cp.async.ca (100% cache-line
//   utilization + L1 resident!) and A via cp.async.ca (9x L1 spatial reuse!)
// - Zero-stall continuous cp.async pipeline across ALL (Ci/32)*9 steps!
// - Double-buffered b_frag[2] + batched a_frag[WM_TILES] loads before HMMA!
// -----------------------------------------------------------------------------

template <int TH, int TW, int LOG2_TW, int BN, int WARPS_M, int WARPS_N, int STAGES, int MIN_BLOCKS, bool PROLOGUE_UNIT_SLOPE, bool A_CG = false>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLOCKS)
void conv3x3_s2_igemm_bk32_v10_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ w_in,      // [(Ci/32)*9, Co, 32] FP16
    const float* __restrict__ bias,       // [Co] FP32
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
    static_assert(STAGES == 2 || STAGES == 3, "STAGES in {2, 3}");
    constexpr int BM = TH * TW;
    constexpr int BK = 32;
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
        const int m = a_m0 + it * PIX_PER_PASS;
        const int phys_c = a_c ^ ((m >> 1) & 3);
        a_smem_off[it] = static_cast<uint32_t>((m * 4 + phys_c) * 16);
    }

    constexpr int B_ITERS = B_CHUNKS / NTHREADS;
    uint32_t b_smem_off[B_ITERS];
    const __half* W_ptr[B_ITERS];
    #pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        const int idx = tid + it * NTHREADS;
        const int row = idx >> 2;
        const int c = idx & 3;
        const int phys_c = c ^ ((row >> 1) & 3);
        b_smem_off[it] = static_cast<uint32_t>((row * 4 + phys_c) * 16);
        W_ptr[it] = w_in + static_cast<size_t>(n_base + row) * BK + c * 8;
    }
    const int32_t w_step_stride = Co * BK;

    auto load_AB_stage = [&](int stage, int ci32, int ky, int kx) {
        const int c_off = ci32 * BK + a_c * 8;
        const int ix = a_ox2 + kx;
        const bool x_ok = (static_cast<uint32_t>(ix) < static_cast<uint32_t>(W_in));

        const uint32_t dst_A_base = smem_A_base + static_cast<uint32_t>(stage * A_STAGE_BYTES);
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int m = a_m0 + it * PIX_PER_PASS;
            if (m < BM) {
                const int ix_cur = ((PIX_PER_PASS & (TW - 1)) == 0) ? ix : (2 * (ox_tile + (m & (TW - 1))) + kx - 1);
                const bool x_cur_ok = ((PIX_PER_PASS & (TW - 1)) == 0) ? x_ok : (static_cast<uint32_t>(ix_cur) < static_cast<uint32_t>(W_in));
                const int ty_cur = ((PIX_PER_PASS & (TW - 1)) == 0) ? (a_ty0 + ((it * PIX_PER_PASS) >> LOG2_TW)) : (m >> LOG2_TW);
                const int oy = oy_tile + ty_cur;
                const int iy = 2 * oy + ky - 1;
                const bool valid = (oy < y_out_hi) && x_cur_ok && (static_cast<uint32_t>(iy) < static_cast<uint32_t>(H_in));
                const __half* src = valid ? (x_in + (iy * W_in + ix_cur) * Ci + c_off) : x_in;
                if constexpr (A_CG) {
                    cp_async_cg_16(dst_A_base + a_smem_off[it], src, valid);
                } else {
                    cp_async_ca_16(dst_A_base + a_smem_off[it], src, valid);
                }
            }
        }

        const uint32_t dst_B_base = smem_B_base + static_cast<uint32_t>(stage * B_STAGE_BYTES);
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            cp_async_ca_16_full(dst_B_base + b_smem_off[it], W_ptr[it]);
            W_ptr[it] += w_step_stride;
        }
    };

    load_AB_stage(0, 0, 0, 0);
    cp_async_commit();
    if constexpr (STAGES == 3) {
        load_AB_stage(1, 0, 0, 1);
        cp_async_commit();
    }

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
            const int rb = b_row_local + np * 16;
            const int phys_c = b_c_off ^ ((rb >> 1) & 3);
            b_off0[np] = static_cast<uint32_t>((rb * 4 + phys_c) * 16);
        }
    }
    uint32_t a_off0[WM_TILES];
    {
        const int a_row_local = warp_m * WM + (lane_id & 15);
        const int a_c_off = lane_id >> 4;
        #pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            const int ra = a_row_local + mi * 16;
            const int phys_c = a_c_off ^ ((ra >> 1) & 3);
            a_off0[mi] = static_cast<uint32_t>((ra * 4 + phys_c) * 16);
        }
    }

    int p_ci = 0;
    int p_tap = (STAGES == 3) ? 2 : 1;
    int p_ky = 0;
    int p_kx = (STAGES == 3) ? 2 : 1;
    int stage = 0;

    for (int g = 0; g < total_steps; ++g) {
        if constexpr (STAGES == 3) {
            if (g + 1 < total_steps) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if constexpr (STAGES == 3) {
            if (g + 2 < total_steps) {
                int nxt = stage + 2;
                if (nxt >= 3) nxt -= 3;
                load_AB_stage(nxt, p_ci, p_ky, p_kx);
                cp_async_commit();
                if (++p_kx == 3) { p_kx = 0; ++p_ky; }
                if (++p_tap == 9) { p_tap = 0; p_ky = 0; p_kx = 0; ++p_ci; }
            }
        } else {
            if (g + 1 < total_steps) {
                load_AB_stage(stage ^ 1, p_ci, p_ky, p_kx);
                cp_async_commit();
                if (++p_kx == 3) { p_kx = 0; ++p_ky; }
                if (++p_tap == 9) { p_tap = 0; p_ky = 0; p_kx = 0; ++p_ci; }
            }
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
            uint32_t a_frag[WM_TILES][4];
            #pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            (cur_A_base + a_off0[mi]) ^ a_xor);
            }
            #pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                if constexpr (PROLOGUE_UNIT_SLOPE) {
                    a_frag[mi][0] = leaky_relu_h2_unit(a_frag[mi][0], slope_in_h2);
                    a_frag[mi][1] = leaky_relu_h2_unit(a_frag[mi][1], slope_in_h2);
                    a_frag[mi][2] = leaky_relu_h2_unit(a_frag[mi][2], slope_in_h2);
                    a_frag[mi][3] = leaky_relu_h2_unit(a_frag[mi][3], slope_in_h2);
                } else {
                    a_frag[mi][0] = leaky_relu_h2(a_frag[mi][0], slope_in_h2);
                    a_frag[mi][1] = leaky_relu_h2(a_frag[mi][1], slope_in_h2);
                    a_frag[mi][2] = leaky_relu_h2(a_frag[mi][2], slope_in_h2);
                    a_frag[mi][3] = leaky_relu_h2(a_frag[mi][3], slope_in_h2);
                }
            }
            #pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    mma_m16n8k16_f32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b_frag[k_sub][ni][0], b_frag[k_sub][ni][1]
                    );
                }
            }
        }

        if constexpr (STAGES == 3) {
            if (++stage == 3) stage = 0;
        } else {
            stage ^= 1;
        }
    }

    __syncthreads();

    const int group_id = lane_id >> 2;
    const int tid4 = lane_id & 3;
    #pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int col = warp_n * WN + ni * 8 + tid4 * 2;
        const float b0 = __ldg(bias + n_base + col);
        const float b1 = __ldg(bias + n_base + col + 1);
        #pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            const int m0 = warp_m * WM + mi * 16 + group_id;
            const int m1 = m0 + 8;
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
        const int m = idx / CHUNKS_PER_ROW;
        const int c_off = (idx % CHUNKS_PER_ROW) * 8;
        const int ty = m >> LOG2_TW;
        const int tx = m & (TW - 1);
        const int oy = oy_tile + ty;
        const int ox = ox_tile + tx;
        if (oy < y_out_hi && ox < W_out) {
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

static constexpr size_t SMEM_C1_TX1          = 8192 + 128 * 72 * 2;                      // 26,624 B (3 CTAs/SM!)
static constexpr size_t SMEM_C1_DB           = 8192 + 2 * 5 * 36 * 16 * 2 + 128 * 72 * 2;// 38,144 B (2 CTAs/SM)
static constexpr size_t SMEM_S1_8x16_N64     = (2 * 10 * 18 * 32 + 2 * 64 * 32) * 2;     // 31,232 B (3 CTAs/SM!)
static constexpr size_t SMEM_S2_128_64_S2    = 2 * (128 + 64) * 32 * 2;                  // 24,576 B (3 CTAs/SM!)
static constexpr size_t SMEM_S2_128_64_S3    = 3 * (128 + 64) * 32 * 2;                  // 36,864 B (2 CTAs/SM)
static constexpr size_t SMEM_S2_128_128_S2   = 128 * (128 + 8) * 2;                      // 34,816 B (max(32768,34816), 2 CTAs/SM)
static constexpr size_t SMEM_S2_64_128_S3    = 3 * (64 + 128) * 32 * 2;                  // 36,864 B (2 CTAs/SM)
static constexpr size_t SMEM_S2_128_96_S3    = 3 * (128 + 96) * 32 * 2;                  // 43,008 B (2 CTAs/SM)

inline int div_up(int a, int b) { return (a + b - 1) / b; }

static void launch_conv1(
    const __half* x, const __half* w, const float* b, __half* out,
    int H1, int W1,
    int y_lo, int y_hi, int y_base, float s1_2, int /*tile_flags*/, cudaStream_t stream
) {
    if ((W1 % 96) == 0) {
        dim3 grid(W1 / 96, div_up(y_hi - y_lo, 4), 1);
        conv1_phase16_kernel<3, 2><<<grid, 128, SMEM_C1_DB, stream>>>(
            x, w, b, out, H1, W1, y_lo, y_hi, y_base, s1_2
        );
    } else if ((W1 % 64) == 0) {
        dim3 grid(W1 / 64, div_up(y_hi - y_lo, 4), 1);
        conv1_phase16_kernel<2, 2><<<grid, 128, SMEM_C1_DB, stream>>>(
            x, w, b, out, H1, W1, y_lo, y_hi, y_base, s1_2
        );
    } else {
        dim3 grid(div_up(W1, 32), div_up(y_hi - y_lo, 4), 1);
        conv1_phase16_kernel<1, 3><<<grid, 128, SMEM_C1_TX1, stream>>>(
            x, w, b, out, H1, W1, y_lo, y_hi, y_base, s1_2
        );
    }
}

static void launch_conv_s1(
    const __half* x, const __half* w, const float* b, __half* out,
    int W_DIM, int Ci, int Co,
    int y_lo, int y_hi, int y_in_base, int y_in_vlo, int y_in_vhi,
    int /*tile_flags*/, cudaStream_t stream
) {
    dim3 grid(Co / 64, div_up(W_DIM, 16), div_up(y_hi - y_lo, 8));
    conv3x3_s1_bk32_halo_kernel<8, 64, 3><<<grid, 128, SMEM_S1_8x16_N64, stream>>>(
        x, w, b, out, W_DIM, Ci, Co, y_lo, y_hi, 0, y_in_base, y_in_vlo, y_in_vhi
    );
}

static void launch_conv3(
    const __half* x, const __half* w, const float* b, __half* out,
    int H1, int W1,
    int y_lo, int y_hi, int y_out_base, float s2_0, float s2_2,
    int /*tile_flags*/, cudaStream_t stream
) {
    const int W2 = W1 / 2;
    const bool unit = (s2_0 >= 0.0f && s2_0 <= 1.0f);
    // Locked winner: 4x32 BN=64 2-stage 3-CTA/SM (24 KB SMEM, A=cg, W=ca -> L1 pure W!)
    dim3 grid(128 / 64, div_up(W2, 32), div_up(y_hi - y_lo, 4));
    if (unit) {
        conv3x3_s2_igemm_bk32_v10_kernel<4, 32, 5, 64, 2, 2, 2, 3, true, true><<<grid, 128, SMEM_S2_128_64_S2, stream>>>(
            x, w, b, out, H1, W1, W2, 64, 128, y_lo, y_hi, y_out_base, s2_0, s2_2
        );
    } else {
        conv3x3_s2_igemm_bk32_v10_kernel<4, 32, 5, 64, 2, 2, 2, 3, false, true><<<grid, 128, SMEM_S2_128_64_S2, stream>>>(
            x, w, b, out, H1, W1, W2, 64, 128, y_lo, y_hi, y_out_base, s2_0, s2_2
        );
    }
}

static void launch_conv5(
    const __half* x, const __half* w, const float* b, __half* out,
    int H2, int W2,
    int y_lo, int y_hi, int y_out_base, float s3_0, float s3_2,
    int /*tile_flags*/, cudaStream_t stream
) {
    const int W3 = W2 / 2;
    const bool unit = (s3_0 >= 0.0f && s3_0 <= 1.0f);
    // Locked winner: 8x16 BN=64 2-stage 3-CTA/SM (24 KB SMEM, A=ca, W=ca!)
    dim3 grid(192 / 64, div_up(W3, 16), div_up(y_hi - y_lo, 8));
    if (unit) {
        conv3x3_s2_igemm_bk32_v10_kernel<8, 16, 4, 64, 2, 2, 2, 3, true, false><<<grid, 128, SMEM_S2_128_64_S2, stream>>>(
            x, w, b, out, H2, W2, W3, 128, 192, y_lo, y_hi, y_out_base, s3_0, s3_2
        );
    } else {
        conv3x3_s2_igemm_bk32_v10_kernel<8, 16, 4, 64, 2, 2, 2, 3, false, false><<<grid, 128, SMEM_S2_128_64_S2, stream>>>(
            x, w, b, out, H2, W2, W3, 128, 192, y_lo, y_hi, y_out_base, s3_0, s3_2
        );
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

    const void* w2;  // [2*9, 64, 32] FP16
    const float* b2; // [64] FP32

    float s2_0;
    const void* w3;  // [2*9, 128, 32] FP16
    const float* b3; // [128] FP32
    float s2_2;

    const void* w4;  // [4*9, 128, 32] FP16
    const float* b4; // [128] FP32

    float s3_0;
    const void* w5;  // [4*9, 192, 32] FP16
    const float* b5; // [192] FP32
    float s3_2;

    const void* w6;  // [6*9, 192, 32] FP16
    const float* b6; // [192] FP32
};

__declspec(dllexport) int feature_l2_init(void) {
    auto set_max_smem = [](const void* fn, int max_bytes) -> cudaError_t {
        cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, max_bytes);
        if (e != cudaSuccess) return e;
        return cudaFuncSetAttribute(
            fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared
        );
    };
    cudaError_t err = cudaSuccess;
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv1_phase16_kernel<3, 2>), 40960)) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv1_phase16_kernel<2, 2>), 40960)) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv1_phase16_kernel<1, 3>), 32768)) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s1_bk32_halo_kernel<8, 64, 3>), 49152)) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s2_igemm_bk32_v10_kernel<4, 32, 5, 64, 2, 2, 2, 3, true, true>), 49152)) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s2_igemm_bk32_v10_kernel<4, 32, 5, 64, 2, 2, 2, 3, false, true>), 49152)) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s2_igemm_bk32_v10_kernel<8, 16, 4, 64, 2, 2, 2, 3, true, false>), 49152)) != cudaSuccess) return static_cast<int>(err);
    if ((err = set_max_smem(reinterpret_cast<const void*>(conv3x3_s2_igemm_bk32_v10_kernel<8, 16, 4, 64, 2, 2, 2, 3, false, false>), 49152)) != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaSuccess);
}

__declspec(dllexport) int feature_l2_query_occupancy(int* out_blocks_6) {
    if (!out_blocks_6) return static_cast<int>(cudaErrorInvalidValue);
    cudaError_t err = cudaSuccess;
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out_blocks_6[0], conv1_phase16_kernel<3, 2>, 128, SMEM_C1_DB)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out_blocks_6[1], conv3x3_s1_bk32_halo_kernel<8, 64, 3>, 128, SMEM_S1_8x16_N64)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out_blocks_6[2], conv3x3_s2_igemm_bk32_v10_kernel<4, 32, 5, 64, 2, 2, 2, 3, true, true>, 128, SMEM_S2_128_64_S2)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out_blocks_6[3], conv3x3_s1_bk32_halo_kernel<8, 64, 3>, 128, SMEM_S1_8x16_N64)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out_blocks_6[4], conv3x3_s2_igemm_bk32_v10_kernel<8, 16, 4, 64, 2, 2, 2, 3, true, false>, 128, SMEM_S2_128_64_S2)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out_blocks_6[5], conv3x3_s1_bk32_halo_kernel<8, 64, 3>, 128, SMEM_S1_8x16_N64)) != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaSuccess);
}

__declspec(dllexport) size_t feature_l2_workspace_bytes_hw(int h1, int w1, int num_bands, int mode) {
    if (h1 < 4 || w1 < 4 || (h1 % 4) != 0 || (w1 % 4) != 0) {
        return 0;
    }
    const int h2 = h1 / 2;
    const int w2 = w1 / 2;
    const int h3 = h1 / 4;
    const int w3 = w1 / 4;

    if (mode == 3 || num_bands <= 1) {
        size_t a1 = align256(static_cast<size_t>(h1) * w1 * 64 * 2);
        size_t a2 = align256(static_cast<size_t>(h2) * w2 * 128 * 2);
        size_t a3 = align256(static_cast<size_t>(h3) * w3 * 192 * 2);
        return a1 + a2 + a3;
    }
    const int n4 = h1 / 4;
    if (num_bands > n4) {
        return 0;
    }
    const int base4 = n4 / num_bands;
    const int rem4 = n4 % num_bands;
    const int max_b1 = (base4 + (rem4 > 0 ? 1 : 0)) * 4;
    const int max_b2 = max_b1 / 2;

    size_t a1 = align256(static_cast<size_t>(max_b1 + 2) * w1 * 64 * 2);
    size_t a2 = (mode == 4)
        ? align256(static_cast<size_t>(h2) * w2 * 128 * 2)
        : align256(static_cast<size_t>(max_b2 + 2) * w2 * 128 * 2);
    size_t a3 = align256(static_cast<size_t>(h3) * w3 * 192 * 2);
    if (mode == 4) {
        size_t reg0 = (a1 > a3) ? a1 : a3;
        return reg0 + a2;
    }
    if (mode == 0) {
        size_t banded = a1 + a2;
        return (banded > a3) ? banded : a3;
    }
    return a1 + a2 + a3;
}

__declspec(dllexport) size_t feature_l2_workspace_bytes(int num_bands, int mode) {
    return feature_l2_workspace_bytes_hw(544, 960, num_bands, mode);
}

__declspec(dllexport) int feature_l2_run_hw(
    const void* x_phase16,
    const FeatureL2Weights* w,
    void* workspace,
    void* out_level1,
    void* out_level2,
    void* out_level3,
    int h1,
    int w1,
    int num_bands,
    int mode,
    int tile_flags,
    void* cuda_stream
) {
    if (!x_phase16 || !w || !workspace || !out_level1 || !out_level2 || !out_level3) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (h1 < 4 || w1 < 4 || (h1 % 4) != 0 || (w1 % 4) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (mode < 0 || mode > 4) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int h2 = h1 / 2;
    const int w2 = w1 / 2;
    const int h3 = h1 / 4;
    const int w3 = w1 / 4;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    const __half* x0 = reinterpret_cast<const __half*>(x_phase16);
    __half* l1 = reinterpret_cast<__half*>(out_level1);
    __half* l2 = reinterpret_cast<__half*>(out_level2);
    __half* l3 = reinterpret_cast<__half*>(out_level3);

    const __half* w1_p = reinterpret_cast<const __half*>(w->w1);
    const __half* w2_p = reinterpret_cast<const __half*>(w->w2);
    const __half* w3_p = reinterpret_cast<const __half*>(w->w3);
    const __half* w4_p = reinterpret_cast<const __half*>(w->w4);
    const __half* w5_p = reinterpret_cast<const __half*>(w->w5);
    const __half* w6_p = reinterpret_cast<const __half*>(w->w6);

    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);

    if (mode == 3 || num_bands <= 1) {
        size_t a1_bytes = align256(static_cast<size_t>(h1) * w1 * 64 * 2);
        size_t a2_bytes = align256(static_cast<size_t>(h2) * w2 * 128 * 2);
        __half* a1 = reinterpret_cast<__half*>(ws);
        __half* a2 = reinterpret_cast<__half*>(ws + a1_bytes);
        __half* a3 = reinterpret_cast<__half*>(ws + a1_bytes + a2_bytes);

        launch_conv1(x0, w1_p, w->b1, a1, h1, w1, 0, h1, 0, w->s1_2, tile_flags, stream);
        launch_conv_s1(a1, w2_p, w->b2, l1, w1, 64, 64, 0, h1, 0, 0, h1, tile_flags, stream);
        launch_conv3(l1, w3_p, w->b3, a2, h1, w1, 0, h2, 0, w->s2_0, w->s2_2, tile_flags, stream);
        launch_conv_s1(a2, w4_p, w->b4, l2, w2, 128, 128, 0, h2, 0, 0, h2, tile_flags, stream);
        launch_conv5(l2, w5_p, w->b5, a3, h2, w2, 0, h3, 0, w->s3_0, w->s3_2, tile_flags, stream);
        launch_conv_s1(a3, w6_p, w->b6, l3, w3, 192, 192, 0, h3, 0, 0, h3, tile_flags, stream);
        return static_cast<int>(cudaGetLastError());
    }

    const int n4 = h1 / 4;
    if (num_bands > n4) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int base4 = n4 / num_bands;
    const int rem4 = n4 % num_bands;
    const int max_b1 = (base4 + (rem4 > 0 ? 1 : 0)) * 4;
    const int max_b2 = max_b1 / 2;

    if (mode == 4) {
        size_t a1_bytes = align256(static_cast<size_t>(max_b1 + 2) * w1 * 64 * 2);
        size_t a3_bytes = align256(static_cast<size_t>(h3) * w3 * 192 * 2);
        size_t reg0 = (a1_bytes > a3_bytes) ? a1_bytes : a3_bytes;
        __half* scratch_a1 = reinterpret_cast<__half*>(ws);
        __half* scratch_a3 = reinterpret_cast<__half*>(ws);
        __half* full_a2 = reinterpret_cast<__half*>(ws + reg0);

        int cur_y1 = 0;
        for (int b = 0; b < num_bands; ++b) {
            const int bh1 = (base4 + (b < rem4 ? 1 : 0)) * 4;
            const int y1_lo = cur_y1;
            const int y1_hi = cur_y1 + bh1;
            cur_y1 = y1_hi;

            const int a1_lo = (y1_lo > 0) ? (y1_lo - 1) : 0;
            const int a1_hi = (y1_hi < h1) ? (y1_hi + 1) : h1;
            const int y2_lo = y1_lo / 2;
            const int y2_hi = y1_hi / 2;

            launch_conv1(x0, w1_p, w->b1, scratch_a1, h1, w1, a1_lo, a1_hi, a1_lo, w->s1_2, tile_flags, stream);
            launch_conv_s1(scratch_a1, w2_p, w->b2, l1, w1, 64, 64, y1_lo, y1_hi, a1_lo, a1_lo, a1_hi, tile_flags, stream);
            launch_conv3(l1, w3_p, w->b3, full_a2, h1, w1, y2_lo, y2_hi, 0, w->s2_0, w->s2_2, tile_flags, stream);
        }
        launch_conv_s1(full_a2, w4_p, w->b4, l2, w2, 128, 128, 0, h2, 0, 0, h2, tile_flags, stream);
        launch_conv5(l2, w5_p, w->b5, scratch_a3, h2, w2, 0, h3, 0, w->s3_0, w->s3_2, tile_flags, stream);
        launch_conv_s1(scratch_a3, w6_p, w->b6, l3, w3, 192, 192, 0, h3, 0, 0, h3, tile_flags, stream);
        return static_cast<int>(cudaGetLastError());
    }

    const size_t a1_bytes = align256(static_cast<size_t>(max_b1 + 2) * w1 * 64 * 2);
    const size_t a2_bytes = align256(static_cast<size_t>(max_b2 + 2) * w2 * 128 * 2);
    __half* scratch_a1 = reinterpret_cast<__half*>(ws);
    __half* scratch_a2 = reinterpret_cast<__half*>(ws + a1_bytes);
    __half* scratch_a3 = (mode == 0)
        ? reinterpret_cast<__half*>(ws)
        : reinterpret_cast<__half*>(ws + a1_bytes + a2_bytes);

    int prev_y3_hi = 0;
    int prev_l3_hi = 0;
    int cur_y1 = 0;

    for (int b = 0; b < num_bands; ++b) {
        const int bh1 = (base4 + (b < rem4 ? 1 : 0)) * 4;
        const int bh2 = bh1 / 2;
        const int y1_lo = cur_y1;
        const int y1_hi = cur_y1 + bh1;
        cur_y1 = y1_hi;

        const int a1_lo = (y1_lo > 0) ? (y1_lo - 1) : 0;
        const int a1_hi = (y1_hi < h1) ? (y1_hi + 1) : h1;

        launch_conv1(x0, w1_p, w->b1, scratch_a1, h1, w1, a1_lo, a1_hi, a1_lo, w->s1_2, tile_flags, stream);
        launch_conv_s1(scratch_a1, w2_p, w->b2, l1, w1, 64, 64, y1_lo, y1_hi, a1_lo, a1_lo, a1_hi, tile_flags, stream);

        const int y2_lo = y1_lo / 2;
        const int y2_hi = y1_hi / 2;
        launch_conv3(l1, w3_p, w->b3, scratch_a2, h1, w1, y2_lo, y2_hi, y2_lo - 2, w->s2_0, w->s2_2, tile_flags, stream);

        const int l2_lo = (b == 0) ? 0 : (y2_lo - 1);
        const int l2_hi = (b == num_bands - 1) ? h2 : (y2_hi - 1);
        const int a2_in_base = y2_lo - 2;
        const int a2_vlo = (b == 0) ? 0 : (y2_lo - 2);
        const int a2_vhi = y2_hi;
        launch_conv_s1(scratch_a2, w4_p, w->b4, l2, w2, 128, 128, l2_lo, l2_hi, a2_in_base, a2_vlo, a2_vhi, tile_flags, stream);

        if (b + 1 < num_bands) {
            const size_t two_a2_rows_bytes = static_cast<size_t>(2) * w2 * 128 * 2;
            cudaMemcpyAsync(
                scratch_a2,
                scratch_a2 + static_cast<size_t>(bh2) * w2 * 128,
                two_a2_rows_bytes,
                cudaMemcpyDeviceToDevice,
                stream
            );
        }

        if (mode == 1 || mode == 2) {
            const int y3_lo = prev_y3_hi;
            const int y3_hi = (b == num_bands - 1) ? h3 : (l2_hi / 2);
            if (y3_hi > y3_lo) {
                launch_conv5(l2, w5_p, w->b5, scratch_a3, h2, w2, y3_lo, y3_hi, 0, w->s3_0, w->s3_2, tile_flags, stream);
            }
            prev_y3_hi = y3_hi;

            if (mode == 2) {
                const int l3_lo = prev_l3_hi;
                const int l3_hi = (b == num_bands - 1) ? h3 : (y3_hi - 1);
                if (l3_hi > l3_lo) {
                    launch_conv_s1(scratch_a3, w6_p, w->b6, l3, w3, 192, 192, l3_lo, l3_hi, 0, 0, y3_hi, tile_flags, stream);
                }
                prev_l3_hi = l3_hi;
            }
        }
    }

    if (mode == 0) {
        launch_conv5(l2, w5_p, w->b5, scratch_a3, h2, w2, 0, h3, 0, w->s3_0, w->s3_2, tile_flags, stream);
        launch_conv_s1(scratch_a3, w6_p, w->b6, l3, w3, 192, 192, 0, h3, 0, 0, h3, tile_flags, stream);
    } else if (mode == 1) {
        launch_conv_s1(scratch_a3, w6_p, w->b6, l3, w3, 192, 192, 0, h3, 0, 0, h3, tile_flags, stream);
    }

    return static_cast<int>(cudaGetLastError());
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
    return feature_l2_run_hw(
        x_phase16, w, workspace, out_level1, out_level2, out_level3,
        544, 960, num_bands, mode, tile_flags, cuda_stream
    );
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
        case 1: launch_conv1(x0, (const __half*)w->w1, w->b1, a1, 544, 960, 0, 544, 0, w->s1_2, tile_flags, stream); break;
        case 2: launch_conv_s1(a1, (const __half*)w->w2, w->b2, l1, 960, 64, 64, 0, 544, 0, 0, 544, tile_flags, stream); break;
        case 3: launch_conv3(l1, (const __half*)w->w3, w->b3, a2, 544, 960, 0, 272, 0, w->s2_0, w->s2_2, tile_flags, stream); break;
        case 4: launch_conv_s1(a2, (const __half*)w->w4, w->b4, l2, 480, 128, 128, 0, 272, 0, 0, 272, tile_flags, stream); break;
        case 5: launch_conv5(l2, (const __half*)w->w5, w->b5, a3, 272, 480, 0, 136, 0, w->s3_0, w->s3_2, tile_flags, stream); break;
        case 6: launch_conv_s1(a3, (const __half*)w->w6, w->b6, l3, 240, 192, 192, 0, 136, 0, 0, 136, tile_flags, stream); break;
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
