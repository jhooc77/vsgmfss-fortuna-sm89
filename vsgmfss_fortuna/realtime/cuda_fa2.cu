// Custom SM89 CUDA FlashAttention-2 + Fused Folded Projections for GMFSS Base Motion (Phase B M2, V3).
//
// Two specialized zero-spill architectures (0 B lmem, 0 LDL/STL, 100% FP32 HMMA.16816.F32 + FP32 softmax):
// 1. 64x64 Branchless (V3-A): 4 warps (128T), 32 KB static SMEM, 2 CTAs/SM (8 warps/SM), Q in regs,
//    folded O*=alpha, branchless inner loop with incremental K pointer.
//    Optimal for Fine (splits=8, L=510 & shifted sub-windows) and general separate-KV paths.
// 2. 32x64 High-Occupancy (V3-C): 4 warps (2M x 2KV, 128T), 32 KB static SMEM, 3 CTAs/SM (12 warps/SM),
//    Q in regs, folded O*=alpha, branchless inner loop, 2M x 2N parallel fused projections.
//    Optimal for Coarse (splits=2, B=1/2, L=2040 & Coarse shifted sub-windows): doubles CTA count
//    (256 -> 512 on B=2, 128 -> 256 on B=1) for ~95% wave efficiency and +6.7% to +12.7% speedup.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <mutex>

#ifdef _WIN32
#define FA2_API extern "C" __declspec(dllexport)
#else
#define FA2_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

// (1 / sqrt(128)) * log2(e)
constexpr float SCALE_LOG2 = 0.12751743082459868f;

__device__ __forceinline__ float neg_inf() {
    return __int_as_float(0xff800000);
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_16_pred(uint32_t smem_addr, const void* gmem_ptr, bool valid) {
    int src_size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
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

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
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

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rcp_nr(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    float err = __fmaf_rn(-x, y, 1.0f);
    return __fmaf_rn(y, err, y);
}

__device__ __forceinline__ float rsqrt_nr(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    float xy = x * y;
    float err = __fmaf_rn(-xy, y, 1.0f);
    return __fmaf_rn(0.5f * y, err, y);
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float2 unpack_half2(uint32_t u) {
    __half2 h = *reinterpret_cast<const __half2*>(&u);
    return __half22float2(h);
}

__device__ __forceinline__ const half* pick4(
    int idx, const half* p0, const half* p1, const half* p2, const half* p3
) {
    return (idx == 0) ? p0 : ((idx == 1) ? p1 : ((idx == 2) ? p2 : p3));
}

__device__ __forceinline__ uint4 ldg_nc_u4(const uint4* ptr) {
    uint4 out;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr)
    );
    return out;
}

__device__ __forceinline__ void gemm_16x128_k128_ldg(
    float out[16][4], const uint32_t a_reg[8][4], const uint4* __restrict__ w_lane
) {
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        out[n][0] = 0.0f; out[n][1] = 0.0f; out[n][2] = 0.0f; out[n][3] = 0.0f;
    }
    uint4 wb0 = ldg_nc_u4(w_lane);
    uint4 wb1 = ldg_nc_u4(w_lane + 32);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int n2 = 0; n2 < 8; ++n2) {
            int idx = k * 8 + n2;
            uint4 b_cur = (idx & 1) ? wb1 : wb0;
            if (idx + 2 < 64) {
                uint4 nxt = ldg_nc_u4(w_lane + (idx + 2) * 32);
                if (idx & 1) wb1 = nxt; else wb0 = nxt;
            }
            mma_m16n8k16_f32(
                out[2 * n2][0], out[2 * n2][1], out[2 * n2][2], out[2 * n2][3],
                a_reg[k][0], a_reg[k][1], a_reg[k][2], a_reg[k][3], b_cur.x, b_cur.y
            );
            mma_m16n8k16_f32(
                out[2 * n2 + 1][0], out[2 * n2 + 1][1], out[2 * n2 + 1][2], out[2 * n2 + 1][3],
                a_reg[k][0], a_reg[k][1], a_reg[k][2], a_reg[k][3], b_cur.z, b_cur.w
            );
        }
    }
}

// ============================================================================
// Cooperative swizzled SMEM load / store primitives (0 bank conflicts, 128T)
// ============================================================================
template <int ROWS>
__device__ __forceinline__ void cp_load_full_fast(
    uint32_t smem_base, uint32_t s_off, const half* __restrict__ g_ptr, int stride
) {
    constexpr int FULL_ITS = ROWS / 8;
    uint32_t s_addr = smem_base + s_off;
    int g_step = 8 * stride;
#pragma unroll
    for (int it = 0; it < FULL_ITS; ++it) {
        cp_async_16(s_addr + static_cast<uint32_t>(it * 2048), g_ptr + it * g_step);
    }
}

template <int ROWS>
__device__ __forceinline__ void cp_load_pred_fast(
    uint32_t smem_base, uint32_t s_off, const half* __restrict__ g_ptr, int stride,
    int valid_rows, const half* __restrict__ safe_ptr, int r_sub
) {
    constexpr int FULL_ITS = ROWS / 8;
    uint32_t s_addr = smem_base + s_off;
    int g_step = 8 * stride;
#pragma unroll
    for (int it = 0; it < FULL_ITS; ++it) {
        int r = it * 8 + r_sub;
        bool v = r < valid_rows;
        cp_async_16_pred(
            s_addr + static_cast<uint32_t>(it * 2048),
            v ? (g_ptr + it * g_step) : safe_ptr,
            v
        );
    }
}

template <int ROWS>
__device__ __forceinline__ void cp_load_full(
    uint32_t smem_base, const half* __restrict__ gmem_base, int stride, int tid
) {
    int r_sub = tid >> 4;
    int c = tid & 15;
    uint32_t s_off = static_cast<uint32_t>((r_sub * 16 + (c ^ r_sub)) * 16);
    cp_load_full_fast<ROWS>(smem_base, s_off, gmem_base + r_sub * stride + c * 8, stride);
}

template <int ROWS>
__device__ __forceinline__ void cp_load_pred(
    uint32_t smem_base, const half* __restrict__ gmem_base, int stride,
    int valid_rows, const half* __restrict__ safe_ptr, int tid
) {
    int r_sub = tid >> 4;
    int c = tid & 15;
    uint32_t s_off = static_cast<uint32_t>((r_sub * 16 + (c ^ r_sub)) * 16);
    cp_load_pred_fast<ROWS>(
        smem_base, s_off, gmem_base + r_sub * stride + c * 8, stride, valid_rows, safe_ptr, r_sub
    );
}

template <int ROWS>
__device__ __forceinline__ void store_smem_gmem(
    half* __restrict__ gmem_base, const uint4* __restrict__ smem_u4, int valid_rows, int tid
) {
    constexpr int FULL_ITS = ROWS / 8;
    int r_sub = tid >> 4;
    int c = tid & 15;
    asm volatile("" : "+r"(r_sub), "+r"(c));
    int c_swz = c ^ r_sub;
    uint4* dst = reinterpret_cast<uint4*>(gmem_base);
#pragma unroll
    for (int it = 0; it < FULL_ITS; ++it) {
        int r = it * 8 + r_sub;
        if (r < valid_rows) {
            dst[r * 16 + c] = smem_u4[r * 16 + c_swz];
        }
    }
}

__device__ __forceinline__ void load_a_from_smem(
    uint32_t a_reg[8][4], uint32_t smem_base, int warp_m, int lane
) {
    uint32_t lane_r = static_cast<uint32_t>(warp_m * 16 + (lane & 15));
    uint32_t lane_c0 = static_cast<uint32_t>((lane >> 4) ^ (lane & 7));
    uint32_t row_base = smem_base + lane_r * 256u;
    asm volatile("" : "+r"(row_base), "+r"(lane_c0));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t c_swz = static_cast<uint32_t>(2 * k) ^ lane_c0;
        ldmatrix_x4(a_reg[k][0], a_reg[k][1], a_reg[k][2], a_reg[k][3], row_base + c_swz * 16u);
    }
}

__device__ __forceinline__ void store_o_to_smem_scaled(
    uint32_t* smem_u32_ptr, const float o_reg[16][4], float inv_l0, float inv_l1,
    int warp_id, int lane
) {
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = warp_id * 16 + g;
    int r1 = r0 + 8;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        int c_swz = c ^ g;
        smem_u32_ptr[(r0 * 16 + c_swz) * 4 + t] = pack_half2(o_reg[c][0] * inv_l0, o_reg[c][1] * inv_l0);
        smem_u32_ptr[(r1 * 16 + c_swz) * 4 + t] = pack_half2(o_reg[c][2] * inv_l1, o_reg[c][3] * inv_l1);
    }
}

__device__ __forceinline__ void store_acc8_to_smem_32x128(
    uint32_t* smem_u32_ptr, const float acc[8][4], int warp_m, int warp_kv, int lane
) {
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = warp_m * 16 + g;
    int r1 = r0 + 8;
    int c_base = warp_kv * 8;
    asm volatile("" : "+r"(g), "+r"(r0), "+r"(r1), "+r"(c_base));
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        int c_swz = (c_base + c) ^ g;
        smem_u32_ptr[(r0 * 16 + c_swz) * 4 + t] = pack_half2(acc[c][0], acc[c][1]);
        smem_u32_ptr[(r1 * 16 + c_swz) * 4 + t] = pack_half2(acc[c][2], acc[c][3]);
    }
}

// Zero-MOV GEMM with double-buffered B ldmatrix_x4 prefetch: [16,128] @ [8*N_TILES, 128]^T
template <int N_TILES>
__device__ __forceinline__ void gemm_16xN_k128_areg(
    float out[N_TILES][4], const uint32_t a_reg[8][4], uint32_t w_smem_base, int lane
) {
#pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
        out[n][0] = 0.0f; out[n][1] = 0.0f; out[n][2] = 0.0f; out[n][3] = 0.0f;
    }
    uint32_t lane_n = static_cast<uint32_t>(((lane >> 4) << 3) | (lane & 7));
    uint32_t lane_c0 = static_cast<uint32_t>(((lane >> 3) & 1) ^ (lane & 7));
    uint32_t w_n_base = w_smem_base + lane_n * 256u;
    asm volatile("" : "+r"(w_n_base), "+r"(lane_c0));
    constexpr int N2_MAX = N_TILES / 2;
    uint32_t bc[4], bn[4];
    ldmatrix_x4(bc[0], bc[1], bc[2], bc[3], w_n_base + lane_c0 * 16u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t base_k = w_n_base + (static_cast<uint32_t>(2 * k) ^ lane_c0) * 16u;
        uint32_t base_kn = (k < 7) ? (w_n_base + (static_cast<uint32_t>(2 * (k + 1)) ^ lane_c0) * 16u) : base_k;
#pragma unroll
        for (int n2 = 0; n2 < N2_MAX; ++n2) {
            if (n2 + 1 < N2_MAX) {
                ldmatrix_x4(bn[0], bn[1], bn[2], bn[3], base_k + static_cast<uint32_t>((n2 + 1) * 16 * 256));
            } else if (k + 1 < 8) {
                ldmatrix_x4(bn[0], bn[1], bn[2], bn[3], base_kn);
            }
            mma_m16n8k16_f32(
                out[2 * n2][0], out[2 * n2][1], out[2 * n2][2], out[2 * n2][3],
                a_reg[k][0], a_reg[k][1], a_reg[k][2], a_reg[k][3], bc[0], bc[1]
            );
            mma_m16n8k16_f32(
                out[2 * n2 + 1][0], out[2 * n2 + 1][1], out[2 * n2 + 1][2], out[2 * n2 + 1][3],
                a_reg[k][0], a_reg[k][1], a_reg[k][2], a_reg[k][3], bc[2], bc[3]
            );
            bc[0] = bn[0]; bc[1] = bn[1]; bc[2] = bn[2]; bc[3] = bn[3];
        }
    }
}

// ============================================================================
// Core FA2 softmax + PV step with O *= alpha FOLDED into c == 0 PV loop
// ============================================================================
template <int BN, bool FIRST, bool IS_TAIL>
__device__ __forceinline__ void fa2_softmax_pv(
    float s_reg[BN / 8][4],
    float o_reg[16][4],
    float& m0, float& m1,
    float& l0, float& l1,
    uint32_t v_smem,
    int rem,
    int lane
) {
    constexpr int N_TILES = BN / 8;
    constexpr int C_CHUNKS = BN / 16;

    if constexpr (IS_TAIL) {
        int t = lane & 3;
        float ninf = neg_inf();
#pragma unroll
        for (int n = 0; n < N_TILES; ++n) {
            int col0 = n * 8 + t * 2;
            int col1 = col0 + 1;
            if (col0 >= rem) { s_reg[n][0] = ninf; s_reg[n][2] = ninf; }
            if (col1 >= rem) { s_reg[n][1] = ninf; s_reg[n][3] = ninf; }
        }
    }

    float tmax0 = fmaxf(s_reg[0][0], s_reg[0][1]);
    float tmax1 = fmaxf(s_reg[0][2], s_reg[0][3]);
#pragma unroll
    for (int n = 1; n < N_TILES; ++n) {
        tmax0 = fmaxf(tmax0, fmaxf(s_reg[n][0], s_reg[n][1]));
        tmax1 = fmaxf(tmax1, fmaxf(s_reg[n][2], s_reg[n][3]));
    }
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, 1));
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, 2));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffff, tmax1, 1));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffff, tmax1, 2));

    [[maybe_unused]] float alpha0 = 1.0f;
    [[maybe_unused]] float alpha1 = 1.0f;
    if constexpr (FIRST) {
        m0 = tmax0;
        m1 = tmax1;
        l0 = 0.0f;
        l1 = 0.0f;
    } else {
        float m0_new = fmaxf(m0, tmax0);
        float m1_new = fmaxf(m1, tmax1);
        alpha0 = exp2_approx((m0 - m0_new) * SCALE_LOG2);
        alpha1 = exp2_approx((m1 - m1_new) * SCALE_LOG2);
        l0 *= alpha0;
        l1 *= alpha1;
        m0 = m0_new;
        m1 = m1_new;
    }

    float nms0 = -m0 * SCALE_LOG2;
    float nms1 = -m1 * SCALE_LOG2;
    float lsum0 = 0.0f;
    float lsum1 = 0.0f;
    uint32_t lane_r = static_cast<uint32_t>(lane & 15);
    uint32_t lane_c0 = static_cast<uint32_t>((lane >> 4) ^ (lane & 7));
    asm volatile("" : "+r"(lane_c0));

    if constexpr (!IS_TAIL) {
        // Interleaved exp2 + double-buffered ldmatrix_x4_trans PV loop + hoisted O rescale (zero FMUL->HMMA RAW stall!)
        auto eval_exp2_pair = [&](int n_idx, int row_hi, float& ls) -> uint32_t {
            float nms = row_hi ? nms1 : nms0;
            float p0 = exp2_approx(__fmaf_rn(s_reg[n_idx][row_hi ? 2 : 0], SCALE_LOG2, nms));
            float p1 = exp2_approx(__fmaf_rn(s_reg[n_idx][row_hi ? 3 : 1], SCALE_LOG2, nms));
            ls += p0 + p1;
            return pack_half2(p0, p1);
        };
        uint32_t v_base0 = v_smem + lane_r * 256u;
        uint32_t vc[4], vn[4];
        ldmatrix_x4_trans(vc[0], vc[1], vc[2], vc[3], v_base0 + lane_c0 * 16u);

        uint32_t pa0 = eval_exp2_pair(0, 0, lsum0);
        uint32_t pa1 = eval_exp2_pair(0, 1, lsum1);
        uint32_t pa2 = eval_exp2_pair(1, 0, lsum0);
        uint32_t pa3 = eval_exp2_pair(1, 1, lsum1);

        // 1-step-ahead O rescale: scale o_reg[0..1] overlapped with pa0..pa3, then
        // hide the remaining 56 FMULs behind c == 0 HMMAs (zero FMUL->HMMA RAW stall)!
        if constexpr (FIRST) {
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                o_reg[d][0] = 0.0f; o_reg[d][1] = 0.0f;
                o_reg[d][2] = 0.0f; o_reg[d][3] = 0.0f;
            }
        } else {
            o_reg[0][0] *= alpha0; o_reg[0][1] *= alpha0; o_reg[0][2] *= alpha1; o_reg[0][3] *= alpha1;
            o_reg[1][0] *= alpha0; o_reg[1][1] *= alpha0; o_reg[1][2] *= alpha1; o_reg[1][3] *= alpha1;
        }

#pragma unroll
        for (int c = 0; c < C_CHUNKS; ++c) {
            uint32_t v_row_base = v_base0 + static_cast<uint32_t>(c * 16) * 256u;
            uint32_t v_row_nxt = v_base0 + static_cast<uint32_t>((c + 1) * 16) * 256u;
            uint32_t np0, np1, np2, np3;
#pragma unroll
            for (int d2 = 0; d2 < 8; ++d2) {
                if (d2 + 1 < 8) {
                    uint32_t c_swz_n = static_cast<uint32_t>(2 * (d2 + 1)) ^ lane_c0;
                    ldmatrix_x4_trans(vn[0], vn[1], vn[2], vn[3], v_row_base + c_swz_n * 16u);
                } else if (c + 1 < C_CHUNKS) {
                    ldmatrix_x4_trans(vn[0], vn[1], vn[2], vn[3], v_row_nxt + lane_c0 * 16u);
                }
                mma_m16n8k16_f32(
                    o_reg[2 * d2][0], o_reg[2 * d2][1], o_reg[2 * d2][2], o_reg[2 * d2][3],
                    pa0, pa1, pa2, pa3, vc[0], vc[1]
                );
                if constexpr (!FIRST) {
                    if (c == 0 && d2 + 1 < 8) {
                        o_reg[2 * d2 + 2][0] *= alpha0; o_reg[2 * d2 + 2][1] *= alpha0;
                        o_reg[2 * d2 + 2][2] *= alpha1; o_reg[2 * d2 + 2][3] *= alpha1;
                    }
                }
                if (c + 1 < C_CHUNKS) {
                    if (d2 == 0) np0 = eval_exp2_pair(2 * c + 2, 0, lsum0);
                    else if (d2 == 2) np1 = eval_exp2_pair(2 * c + 2, 1, lsum1);
                    else if (d2 == 4) np2 = eval_exp2_pair(2 * c + 3, 0, lsum0);
                    else if (d2 == 6) np3 = eval_exp2_pair(2 * c + 3, 1, lsum1);
                }
                mma_m16n8k16_f32(
                    o_reg[2 * d2 + 1][0], o_reg[2 * d2 + 1][1], o_reg[2 * d2 + 1][2], o_reg[2 * d2 + 1][3],
                    pa0, pa1, pa2, pa3, vc[2], vc[3]
                );
                if constexpr (!FIRST) {
                    if (c == 0 && d2 + 1 < 8) {
                        o_reg[2 * d2 + 3][0] *= alpha0; o_reg[2 * d2 + 3][1] *= alpha0;
                        o_reg[2 * d2 + 3][2] *= alpha1; o_reg[2 * d2 + 3][3] *= alpha1;
                    }
                }
                vc[0] = vn[0]; vc[1] = vn[1]; vc[2] = vn[2]; vc[3] = vn[3];
            }
            if (c + 1 < C_CHUNKS) {
                pa0 = np0; pa1 = np1; pa2 = np2; pa3 = np3;
            }
        }
    } else {
        // Double-buffered ldmatrix_x4_trans + interleaved exp2 + hoisted O rescale on tail tiles!
        auto eval_exp2_pair = [&](int n_idx, int row_hi, float& ls) -> uint32_t {
            float nms = row_hi ? nms1 : nms0;
            float p0 = exp2_approx(__fmaf_rn(s_reg[n_idx][row_hi ? 2 : 0], SCALE_LOG2, nms));
            float p1 = exp2_approx(__fmaf_rn(s_reg[n_idx][row_hi ? 3 : 1], SCALE_LOG2, nms));
            ls += p0 + p1;
            return pack_half2(p0, p1);
        };
        uint32_t v_base0 = v_smem + lane_r * 256u;
        uint32_t vc[4], vn[4];
        ldmatrix_x4_trans(vc[0], vc[1], vc[2], vc[3], v_base0 + lane_c0 * 16u);

        uint32_t pa0 = eval_exp2_pair(0, 0, lsum0);
        uint32_t pa1 = eval_exp2_pair(0, 1, lsum1);
        uint32_t pa2 = eval_exp2_pair(1, 0, lsum0);
        uint32_t pa3 = eval_exp2_pair(1, 1, lsum1);

#pragma unroll
        for (int d = 0; d < 16; ++d) {
            if constexpr (FIRST) {
                o_reg[d][0] = 0.0f; o_reg[d][1] = 0.0f;
                o_reg[d][2] = 0.0f; o_reg[d][3] = 0.0f;
            } else {
                o_reg[d][0] *= alpha0; o_reg[d][1] *= alpha0;
                o_reg[d][2] *= alpha1; o_reg[d][3] *= alpha1;
            }
        }

#pragma unroll
        for (int c = 0; c < C_CHUNKS; ++c) {
            if (c * 16 >= rem) break;
            bool has_next = ((c + 1) < C_CHUNKS) && ((c + 1) * 16 < rem);
            uint32_t v_row_base = v_base0 + static_cast<uint32_t>(c * 16) * 256u;
            uint32_t v_row_nxt = v_base0 + static_cast<uint32_t>((c + 1) * 16) * 256u;
            uint32_t np0, np1, np2, np3;
#pragma unroll
            for (int d2 = 0; d2 < 8; ++d2) {
                if (d2 + 1 < 8) {
                    uint32_t c_swz_n = static_cast<uint32_t>(2 * (d2 + 1)) ^ lane_c0;
                    ldmatrix_x4_trans(vn[0], vn[1], vn[2], vn[3], v_row_base + c_swz_n * 16u);
                } else if (has_next) {
                    ldmatrix_x4_trans(vn[0], vn[1], vn[2], vn[3], v_row_nxt + lane_c0 * 16u);
                }
                mma_m16n8k16_f32(
                    o_reg[2 * d2][0], o_reg[2 * d2][1], o_reg[2 * d2][2], o_reg[2 * d2][3],
                    pa0, pa1, pa2, pa3, vc[0], vc[1]
                );
                if (has_next) {
                    if (d2 == 0) np0 = eval_exp2_pair(2 * c + 2, 0, lsum0);
                    else if (d2 == 2) np1 = eval_exp2_pair(2 * c + 2, 1, lsum1);
                    else if (d2 == 4) np2 = eval_exp2_pair(2 * c + 3, 0, lsum0);
                    else if (d2 == 6) np3 = eval_exp2_pair(2 * c + 3, 1, lsum1);
                }
                mma_m16n8k16_f32(
                    o_reg[2 * d2 + 1][0], o_reg[2 * d2 + 1][1], o_reg[2 * d2 + 1][2], o_reg[2 * d2 + 1][3],
                    pa0, pa1, pa2, pa3, vc[2], vc[3]
                );
                vc[0] = vn[0]; vc[1] = vn[1]; vc[2] = vn[2]; vc[3] = vn[3];
            }
            if (has_next) {
                pa0 = np0; pa1 = np1; pa2 = np2; pa3 = np3;
            }
        }
    }

    l0 += lsum0;
    l1 += lsum1;
}

// ============================================================================
// V3-A Attention Core: 64x64 Branchless Hot Loop (K===V, PRELOADED in buf0)
// ============================================================================
__device__ __forceinline__ void attend_same_kv_64(
    const uint32_t q_reg[8][4],
    float o_reg[16][4],
    float& inv_l0, float& inv_l1,
    const half* __restrict__ k_base,
    int sk, int length,
    uint32_t buf0, uint32_t buf1,
    int tid, int lane
) {
    int r_sub = tid >> 4;
    int c = tid & 15;
    uint32_t s_off = static_cast<uint32_t>((r_sub * 16 + (c ^ r_sub)) * 16);
    const half* k_g = k_base + r_sub * sk + c * 8;
    int k_step = 64 * sk;
    int full_tiles = length >> 6;
    int rem = length & 63;
    float m0 = 0.0f, m1 = 0.0f, l0 = 0.0f, l1 = 0.0f;

    cp_async_wait<0>();
    __syncthreads();

    if (full_tiles == 0) {
        float s_reg[8][4];
        gemm_16xN_k128_areg<8>(s_reg, q_reg, buf0, lane);
        fa2_softmax_pv<64, true, true>(s_reg, o_reg, m0, m1, l0, l1, buf0, rem, lane);
    } else {
        k_g += k_step;
        if (full_tiles > 1) {
            cp_load_full_fast<64>(buf1, s_off, k_g, sk);
            cp_async_commit();
        } else if (rem > 0) {
            cp_load_pred_fast<64>(buf1, s_off, k_g, sk, rem, k_base, r_sub);
            cp_async_commit();
        }
        {
            float s_reg[8][4];
            gemm_16xN_k128_areg<8>(s_reg, q_reg, buf0, lane);
            fa2_softmax_pv<64, true, false>(s_reg, o_reg, m0, m1, l0, l1, buf0, 64, lane);
        }
        if (full_tiles > 1 || rem > 0) {
            cp_async_wait<0>();
            __syncthreads();
        }

        uint32_t cur = buf1, nxt = buf0;
        for (int tile = 1; tile < full_tiles - 1; ++tile) {
            k_g += k_step;
            cp_load_full_fast<64>(nxt, s_off, k_g, sk);
            cp_async_commit();

            float s_reg[8][4];
            gemm_16xN_k128_areg<8>(s_reg, q_reg, cur, lane);
            fa2_softmax_pv<64, false, false>(s_reg, o_reg, m0, m1, l0, l1, cur, 64, lane);

            cp_async_wait<0>();
            __syncthreads();
            uint32_t tmp = cur; cur = nxt; nxt = tmp;
        }

        if (full_tiles >= 2) {
            if (rem > 0) {
                k_g += k_step;
                cp_load_pred_fast<64>(nxt, s_off, k_g, sk, rem, k_base, r_sub);
                cp_async_commit();
            }
            float s_reg[8][4];
            gemm_16xN_k128_areg<8>(s_reg, q_reg, cur, lane);
            fa2_softmax_pv<64, false, false>(s_reg, o_reg, m0, m1, l0, l1, cur, 64, lane);
            if (rem > 0) {
                cp_async_wait<0>();
                __syncthreads();
                cur = nxt;
            }
        }

        if (rem > 0) {
            float s_reg[8][4];
            gemm_16xN_k128_areg<8>(s_reg, q_reg, cur, lane);
            fa2_softmax_pv<64, false, true>(s_reg, o_reg, m0, m1, l0, l1, cur, rem, lane);
        }
    }

    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    inv_l0 = rcp_nr(l0);
    inv_l1 = rcp_nr(l1);
}

// ============================================================================
// Separate K != V Attention Core (64x64, full FP32 acc, overlapped cp.async)
// ============================================================================
__device__ __forceinline__ void attend_separate_kv_64(
    const uint32_t q_reg[8][4],
    float o_reg[16][4],
    float& inv_l0, float& inv_l1,
    const half* __restrict__ k_base,
    const half* __restrict__ v_base,
    int sk, int sv, int length,
    uint32_t buf0, uint32_t buf1,
    int tid, int lane
) {
    int r_sub = tid >> 4;
    int c = tid & 15;
    uint32_t s_off = static_cast<uint32_t>((r_sub * 16 + (c ^ r_sub)) * 16);
    const half* k_g = k_base + r_sub * sk + c * 8;
    const half* v_g = v_base + r_sub * sv + c * 8;
    int k_step = 64 * sk, v_step = 64 * sv;
    int full_tiles = length >> 6;
    int rem = length & 63;
    float m0 = 0.0f, m1 = 0.0f, l0 = 0.0f, l1 = 0.0f;

    if (full_tiles > 0) cp_load_full_fast<64>(buf0, s_off, k_g, sk);
    else cp_load_pred_fast<64>(buf0, s_off, k_g, sk, rem, k_base, r_sub);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    if (full_tiles == 0) {
        cp_load_pred_fast<64>(buf1, s_off, v_g, sv, rem, v_base, r_sub);
        cp_async_commit();
        float s_reg[8][4];
        gemm_16xN_k128_areg<8>(s_reg, q_reg, buf0, lane);
        cp_async_wait<0>();
        __syncthreads();
        fa2_softmax_pv<64, true, true>(s_reg, o_reg, m0, m1, l0, l1, buf1, rem, lane);
    } else {
        // Tile 0
        cp_load_full_fast<64>(buf1, s_off, v_g, sv);
        cp_async_commit();
        {
            float s_reg[8][4];
            gemm_16xN_k128_areg<8>(s_reg, q_reg, buf0, lane);
            cp_async_wait<0>();
            __syncthreads();
            k_g += k_step;
            if (full_tiles > 1) { cp_load_full_fast<64>(buf0, s_off, k_g, sk); cp_async_commit(); }
            else if (rem > 0) { cp_load_pred_fast<64>(buf0, s_off, k_g, sk, rem, k_base, r_sub); cp_async_commit(); }
            fa2_softmax_pv<64, true, false>(s_reg, o_reg, m0, m1, l0, l1, buf1, 64, lane);
            if (full_tiles > 1 || rem > 0) { cp_async_wait<0>(); __syncthreads(); }
        }
        // Branchless middle full tiles
        for (int tile = 1; tile < full_tiles - 1; ++tile) {
            v_g += v_step;
            cp_load_full_fast<64>(buf1, s_off, v_g, sv);
            cp_async_commit();
            float s_reg[8][4];
            gemm_16xN_k128_areg<8>(s_reg, q_reg, buf0, lane);
            cp_async_wait<0>();
            __syncthreads();
            k_g += k_step;
            cp_load_full_fast<64>(buf0, s_off, k_g, sk);
            cp_async_commit();
            fa2_softmax_pv<64, false, false>(s_reg, o_reg, m0, m1, l0, l1, buf1, 64, lane);
            cp_async_wait<0>();
            __syncthreads();
        }
        // Last full tile
        if (full_tiles >= 2) {
            v_g += v_step;
            cp_load_full_fast<64>(buf1, s_off, v_g, sv);
            cp_async_commit();
            float s_reg[8][4];
            gemm_16xN_k128_areg<8>(s_reg, q_reg, buf0, lane);
            cp_async_wait<0>();
            __syncthreads();
            if (rem > 0) { k_g += k_step; cp_load_pred_fast<64>(buf0, s_off, k_g, sk, rem, k_base, r_sub); cp_async_commit(); }
            fa2_softmax_pv<64, false, false>(s_reg, o_reg, m0, m1, l0, l1, buf1, 64, lane);
            if (rem > 0) { cp_async_wait<0>(); __syncthreads(); }
        }
        // Tail
        if (rem > 0) {
            v_g += v_step;
            cp_load_pred_fast<64>(buf1, s_off, v_g, sv, rem, v_base, r_sub);
            cp_async_commit();
            float s_reg[8][4];
            gemm_16xN_k128_areg<8>(s_reg, q_reg, buf0, lane);
            cp_async_wait<0>();
            __syncthreads();
            fa2_softmax_pv<64, false, true>(s_reg, o_reg, m0, m1, l0, l1, buf1, rem, lane);
        }
    }

    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    inv_l0 = rcp_nr(l0);
    inv_l1 = rcp_nr(l1);
}

// ============================================================================
// V3-C Attention Core: 32x64 (2M x 2KV, 3 CTAs/SM = 12w/SM, K[0] preloaded in smem[1])
// Outputs swizzled 32x128 FP16 directly into smem[1][0..8KB] and ends with __syncthreads().
// ============================================================================
__device__ __forceinline__ void attend_same_kv_32x64(
    const uint32_t q_reg[8][4],
    const half* __restrict__ k_base,
    const half* __restrict__ k_safe_root,
    int sk, int length,
    half smem[2][64 * 128],
    int tid, int warp_m, int warp_kv, int lane
) {
    int r_sub = tid >> 4;
    int c = tid & 15;
    uint32_t s_off = static_cast<uint32_t>((r_sub * 16 + (c ^ r_sub)) * 16);
    const half* k_g = k_base + r_sub * sk + c * 8;
    int k_step = 64 * sk;
    uint32_t b0 = smem_u32(smem[0]);
    uint32_t b1 = smem_u32(smem[1]);
    uint32_t kv_off = static_cast<uint32_t>(warp_kv * 32 * 256);
    int full_tiles = length >> 6;
    int rem = length & 63;

    float o_reg[16][4];
    float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0f, l1 = 0.0f;

    cp_async_wait<0>();
    __syncthreads();

    if (full_tiles == 0) {
        int rem_half = warp_kv ? (rem - 32) : min(rem, 32);
        if (rem_half > 0) {
            float s_reg[4][4];
            gemm_16xN_k128_areg<4>(s_reg, q_reg, b1 + kv_off, lane);
            fa2_softmax_pv<32, true, true>(s_reg, o_reg, m0, m1, l0, l1, b1 + kv_off, rem_half, lane);
        } else {
#pragma unroll
            for (int cc = 0; cc < 16; ++cc) {
                o_reg[cc][0] = 0.0f; o_reg[cc][1] = 0.0f; o_reg[cc][2] = 0.0f; o_reg[cc][3] = 0.0f;
            }
        }
    } else {
        k_g += k_step;
        if (full_tiles > 1) {
            cp_load_full_fast<64>(b0, s_off, k_g, sk);
            cp_async_commit();
        } else if (rem > 0) {
            cp_load_pred_fast<64>(b0, s_off, k_g, sk, rem, k_safe_root, r_sub);
            cp_async_commit();
        }
        {
            float s_reg[4][4];
            gemm_16xN_k128_areg<4>(s_reg, q_reg, b1 + kv_off, lane);
            fa2_softmax_pv<32, true, false>(s_reg, o_reg, m0, m1, l0, l1, b1 + kv_off, 32, lane);
        }
        if (full_tiles > 1 || rem > 0) {
            cp_async_wait<0>();
            __syncthreads();
        }

        uint32_t cur = b0;
        for (int tile = 1; tile < full_tiles - 1; ++tile) {
            uint32_t nxt = (b0 + b1) - cur;
            k_g += k_step;
            cp_load_full_fast<64>(nxt, s_off, k_g, sk);
            cp_async_commit();

            float s_reg[4][4];
            gemm_16xN_k128_areg<4>(s_reg, q_reg, cur + kv_off, lane);
            fa2_softmax_pv<32, false, false>(s_reg, o_reg, m0, m1, l0, l1, cur + kv_off, 32, lane);

            cp_async_wait<0>();
            __syncthreads();
            cur = nxt;
        }

        if (full_tiles >= 2) {
            uint32_t nxt = (b0 + b1) - cur;
            if (rem > 0) {
                k_g += k_step;
                cp_load_pred_fast<64>(nxt, s_off, k_g, sk, rem, k_safe_root, r_sub);
                cp_async_commit();
            }
            float s_reg[4][4];
            gemm_16xN_k128_areg<4>(s_reg, q_reg, cur + kv_off, lane);
            fa2_softmax_pv<32, false, false>(s_reg, o_reg, m0, m1, l0, l1, cur + kv_off, 32, lane);
            if (rem > 0) {
                cp_async_wait<0>();
                __syncthreads();
                cur = nxt;
            }
        }

        if (rem > 0) {
            int rem_half = warp_kv ? (rem - 32) : min(rem, 32);
            if (rem_half > 0) {
                float s_reg[4][4];
                gemm_16xN_k128_areg<4>(s_reg, q_reg, cur + kv_off, lane);
                fa2_softmax_pv<32, false, true>(s_reg, o_reg, m0, m1, l0, l1, cur + kv_off, rem_half, lane);
            }
        }
    }

    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    __syncthreads();

    // Cross-warp KV merge -> packed FP16 swizzled directly in smem[1][0..8KB]
    float* o1_smem = reinterpret_cast<float*>(smem[0]);
    float* ml_smem = reinterpret_cast<float*>(smem[1] + 4096); // byte offset 8 KB
    int g = lane >> 2, t = lane & 3;
    int r0 = warp_m * 16 + g, r1 = r0 + 8;
    asm volatile("" : "+r"(g), "+r"(t), "+r"(r0), "+r"(r1));

    if (warp_kv == 1) {
        if (t == 0) {
            ml_smem[r0 * 2] = m0; ml_smem[r0 * 2 + 1] = l0;
            ml_smem[r1 * 2] = m1; ml_smem[r1 * 2 + 1] = l1;
        }
#pragma unroll
        for (int cc = 0; cc < 16; ++cc) {
            int col = cc * 8 + t * 2;
            o1_smem[r0 * 128 + col] = o_reg[cc][0];
            o1_smem[r0 * 128 + col + 1] = o_reg[cc][1];
            o1_smem[r1 * 128 + col] = o_reg[cc][2];
            o1_smem[r1 * 128 + col + 1] = o_reg[cc][3];
        }
    }
    __syncthreads();

    if (warp_kv == 0) {
        float m0_b = ml_smem[r0 * 2], l0_b = ml_smem[r0 * 2 + 1];
        float m1_b = ml_smem[r1 * 2], l1_b = ml_smem[r1 * 2 + 1];
        float m0_all = fmaxf(m0, m0_b), m1_all = fmaxf(m1, m1_b);
        float w0a = exp2_approx((m0 - m0_all) * SCALE_LOG2);
        float w0b = (l0_b > 0.0f) ? exp2_approx((m0_b - m0_all) * SCALE_LOG2) : 0.0f;
        float w1a = exp2_approx((m1 - m1_all) * SCALE_LOG2);
        float w1b = (l1_b > 0.0f) ? exp2_approx((m1_b - m1_all) * SCALE_LOG2) : 0.0f;
        float inv0 = rcp_nr(l0 * w0a + l0_b * w0b);
        float inv1 = rcp_nr(l1 * w1a + l1_b * w1b);
        w0a *= inv0; w0b *= inv0; w1a *= inv1; w1b *= inv1;
        uint32_t* out_s = reinterpret_cast<uint32_t*>(smem[1]);
        asm volatile("" : "+r"(g), "+r"(r0), "+r"(r1));
#pragma unroll
        for (int cc = 0; cc < 16; ++cc) {
            int col = cc * 8 + t * 2;
            int c_swz = cc ^ g;
            float v0 = o_reg[cc][0] * w0a + o1_smem[r0 * 128 + col] * w0b;
            float v1 = o_reg[cc][1] * w0a + o1_smem[r0 * 128 + col + 1] * w0b;
            float v2 = o_reg[cc][2] * w1a + o1_smem[r1 * 128 + col] * w1b;
            float v3 = o_reg[cc][3] * w1a + o1_smem[r1 * 128 + col + 1] * w1b;
            out_s[(r0 * 16 + c_swz) * 4 + t] = pack_half2(v0, v1);
            out_s[(r1 * 16 + c_swz) * 4 + t] = pack_half2(v2, v3);
        }
    }
    __syncthreads();
}

// ============================================================================
// Warp-quad FP32 LayerNorm helper (64x64)
// ============================================================================
__device__ __forceinline__ void quad_layernorm_stats(
    float o_reg[16][4], float eps, float& inv_std0, float& inv_std1
) {
    float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        sum0 += o_reg[c][0] + o_reg[c][1];
        sum1 += o_reg[c][2] + o_reg[c][3];
    }
    sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
    float mean0 = sum0 * (1.0f / 128.0f);
    float mean1 = sum1 * (1.0f / 128.0f);

    float var0 = 0.0f, var1 = 0.0f;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        o_reg[c][0] -= mean0; o_reg[c][1] -= mean0;
        o_reg[c][2] -= mean1; o_reg[c][3] -= mean1;
        var0 = __fmaf_rn(o_reg[c][0], o_reg[c][0], var0);
        var0 = __fmaf_rn(o_reg[c][1], o_reg[c][1], var0);
        var1 = __fmaf_rn(o_reg[c][2], o_reg[c][2], var1);
        var1 = __fmaf_rn(o_reg[c][3], o_reg[c][3], var1);
    }
    var0 += __shfl_xor_sync(0xffffffff, var0, 1);
    var0 += __shfl_xor_sync(0xffffffff, var0, 2);
    var1 += __shfl_xor_sync(0xffffffff, var1, 1);
    var1 += __shfl_xor_sync(0xffffffff, var1, 2);
    inv_std0 = rsqrt_nr(var0 * (1.0f / 128.0f) + eps);
    inv_std1 = rsqrt_nr(var1 * (1.0f / 128.0f) + eps);
}

// ============================================================================
// Body A: V3-A / V9 64x64 Folded Tile (4 warps, 32 KB SMEM, 2 CTAs/SM)
// LDG_W=true streams prepacked W_q/W_merge/W_cross via LDG.E.128.CONSTANT,
// eliminating 6 __syncthreads(), 96 KB SMEM copy/CTA, and 192 LDSMs/CTA!
// ============================================================================
template <bool CROSS, bool PAIRED, bool LDG_W = false>
__device__ __forceinline__ void folded_body_64(
    const half* __restrict__ Q, const half* __restrict__ K,
    half* __restrict__ Out, half* __restrict__ Updated,
    const half* __restrict__ W_q, const half* __restrict__ W_merge,
    const half* __restrict__ ln_scale, const half* __restrict__ ln_bias,
    const half* __restrict__ W_cross,
    int stream, int other, int64_t off, int row0,
    int64_t bq, int64_t bk, int64_t bo,
    int sq, int sk, int length, int valid_rows, float eps,
    half smem[2][64 * 128], int tid, int warp_id, int lane
) {
    uint32_t buf0 = smem_u32(smem[0]);
    uint32_t buf1 = smem_u32(smem[1]);
    uint32_t q_reg[8][4];
    float o_reg[16][4];

    const half* q_safe = Q + stream * bq + off * sq;
    const half* q_tile = q_safe + static_cast<int64_t>(row0) * sq;

    if constexpr (CROSS) {
        const half* k_base = K + other * bk + off * sk;
        if (valid_rows >= 64) cp_load_full<64>(buf0, q_tile, sq, tid);
        else cp_load_pred<64>(buf0, q_tile, sq, valid_rows, q_safe, tid);
        if (length >= 64) cp_load_full<64>(buf1, k_base, sk, tid);
        else cp_load_pred<64>(buf1, k_base, sk, length, k_base, tid);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
        load_a_from_smem(q_reg, buf0, warp_id, lane);
        __syncthreads();

        float inv_l0, inv_l1;
        attend_same_kv_64(q_reg, o_reg, inv_l0, inv_l1, k_base, sk, length, buf1, buf0, tid, lane);
        __syncthreads();
        store_o_to_smem_scaled(reinterpret_cast<uint32_t*>(smem[0]), o_reg, inv_l0, inv_l1, warp_id, lane);
        __syncthreads();
        store_smem_gmem<64>(Out + stream * bo + (off + row0) * 128, reinterpret_cast<const uint4*>(smem[0]), valid_rows, tid);
        return;
    } else if constexpr (LDG_W) {
        // 1. Load X -> buf0 AND K_self[0] -> buf1 (split commit: wait only for X!)
        if (valid_rows >= 64) cp_load_full<64>(buf0, q_tile, sq, tid);
        else cp_load_pred<64>(buf0, q_tile, sq, valid_rows, q_safe, tid);
        cp_async_commit();
        const half* k_self = K + stream * bk + off * sk;
        if (length >= 64) cp_load_full<64>(buf1, k_self, sk, tid);
        else cp_load_pred<64>(buf1, k_self, sk, length, k_self, tid);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        load_a_from_smem(q_reg, buf0, warp_id, lane);
        gemm_16x128_k128_ldg(o_reg, q_reg, reinterpret_cast<const uint4*>(W_q) + lane);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q_reg[k][0] = pack_half2(o_reg[2 * k][0], o_reg[2 * k][1]);
            q_reg[k][1] = pack_half2(o_reg[2 * k][2], o_reg[2 * k][3]);
            q_reg[k][2] = pack_half2(o_reg[2 * k + 1][0], o_reg[2 * k + 1][1]);
            q_reg[k][3] = pack_half2(o_reg[2 * k + 1][2], o_reg[2 * k + 1][3]);
        }

        // 2. Self-Attention (begins with cp_async_wait<0>(); __syncthreads();)
        float inv_l0, inv_l1;
        attend_same_kv_64(q_reg, o_reg, inv_l0, inv_l1, k_self, sk, length, buf1, buf0, tid, lane);
        __syncthreads();

        // 3. Reload X -> buf0 100% overlapped with pack + Merge(LDG) + LayerNorm!
        if (valid_rows >= 64) cp_load_full<64>(buf0, q_tile, sq, tid);
        else cp_load_pred<64>(buf0, q_tile, sq, valid_rows, q_safe, tid);
        cp_async_commit();
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q_reg[k][0] = pack_half2(o_reg[2 * k][0] * inv_l0, o_reg[2 * k][1] * inv_l0);
            q_reg[k][1] = pack_half2(o_reg[2 * k][2] * inv_l1, o_reg[2 * k][3] * inv_l1);
            q_reg[k][2] = pack_half2(o_reg[2 * k + 1][0] * inv_l0, o_reg[2 * k + 1][1] * inv_l0);
            q_reg[k][3] = pack_half2(o_reg[2 * k + 1][2] * inv_l1, o_reg[2 * k + 1][3] * inv_l1);
        }
        gemm_16x128_k128_ldg(o_reg, q_reg, reinterpret_cast<const uint4*>(W_merge) + lane);

        float inv_std0, inv_std1;
        quad_layernorm_stats(o_reg, eps, inv_std0, inv_std1);

        cp_async_wait<0>();
        __syncthreads();

        // 4. Residual X (buf0) + LN(Merge) -> q_reg & smem[1]
        int g = lane >> 2, t = lane & 3;
        int r0 = warp_id * 16 + g, r1 = r0 + 8;
        uint32_t lane_r = static_cast<uint32_t>(warp_id * 16 + (lane & 15));
        uint32_t lane_c0 = static_cast<uint32_t>((lane >> 4) ^ (lane & 7));
        uint32_t src_row_base = buf0 + lane_r * 256u;
        uint32_t* upd_smem_u32 = reinterpret_cast<uint32_t*>(smem[1]);
        const __half2* sc2 = reinterpret_cast<const __half2*>(ln_scale);
        const __half2* bi2 = reinterpret_cast<const __half2*>(ln_bias);

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t c_swz = static_cast<uint32_t>(2 * k) ^ lane_c0;
            uint32_t s0, s1, s2, s3;
            ldmatrix_x4(s0, s1, s2, s3, src_row_base + c_swz * 16u);
            int c0 = 2 * k, c1 = 2 * k + 1;
            float2 sc_a = __half22float2(sc2[c0 * 4 + t]), bi_a = __half22float2(bi2[c0 * 4 + t]);
            float2 sc_b = __half22float2(sc2[c1 * 4 + t]), bi_b = __half22float2(bi2[c1 * 4 + t]);
            float2 sr0 = unpack_half2(s0), sr1 = unpack_half2(s1), sr2 = unpack_half2(s2), sr3 = unpack_half2(s3);
            uint32_t u0 = pack_half2(__fmaf_rn(o_reg[c0][0] * inv_std0, sc_a.x, bi_a.x) + sr0.x, __fmaf_rn(o_reg[c0][1] * inv_std0, sc_a.y, bi_a.y) + sr0.y);
            uint32_t u1 = pack_half2(__fmaf_rn(o_reg[c0][2] * inv_std1, sc_a.x, bi_a.x) + sr1.x, __fmaf_rn(o_reg[c0][3] * inv_std1, sc_a.y, bi_a.y) + sr1.y);
            uint32_t u2 = pack_half2(__fmaf_rn(o_reg[c1][0] * inv_std0, sc_b.x, bi_b.x) + sr2.x, __fmaf_rn(o_reg[c1][1] * inv_std0, sc_b.y, bi_b.y) + sr2.y);
            uint32_t u3 = pack_half2(__fmaf_rn(o_reg[c1][2] * inv_std1, sc_b.x, bi_b.x) + sr3.x, __fmaf_rn(o_reg[c1][3] * inv_std1, sc_b.y, bi_b.y) + sr3.y);
            q_reg[k][0] = u0; q_reg[k][1] = u1; q_reg[k][2] = u2; q_reg[k][3] = u3;
            upd_smem_u32[(r0 * 16 + (c0 ^ g)) * 4 + t] = u0;
            upd_smem_u32[(r1 * 16 + (c0 ^ g)) * 4 + t] = u1;
            upd_smem_u32[(r0 * 16 + (c1 ^ g)) * 4 + t] = u2;
            upd_smem_u32[(r1 * 16 + (c1 ^ g)) * 4 + t] = u3;
        }
        __syncthreads();

        // 5. Overlap K_other[0] -> buf0 + Updated store (smem[1]) + Q_cross(LDG)!
        if constexpr (PAIRED) {
            const half* k_other = K + other * bk + off * sk;
            if (length >= 64) cp_load_full<64>(buf0, k_other, sk, tid);
            else cp_load_pred<64>(buf0, k_other, sk, length, k_other, tid);
            cp_async_commit();
        }
        store_smem_gmem<64>(Updated + stream * bo + (off + row0) * 128, reinterpret_cast<const uint4*>(smem[1]), valid_rows, tid);
        gemm_16x128_k128_ldg(o_reg, q_reg, reinterpret_cast<const uint4*>(W_cross) + lane);

        if constexpr (!PAIRED) {
            __syncthreads();
            store_o_to_smem_scaled(reinterpret_cast<uint32_t*>(smem[0]), o_reg, 1.0f, 1.0f, warp_id, lane);
            __syncthreads();
            store_smem_gmem<64>(Out + stream * bo + (off + row0) * 128, reinterpret_cast<const uint4*>(smem[0]), valid_rows, tid);
        } else {
            const half* k_other = K + other * bk + off * sk;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                q_reg[k][0] = pack_half2(o_reg[2 * k][0], o_reg[2 * k][1]);
                q_reg[k][1] = pack_half2(o_reg[2 * k][2], o_reg[2 * k][3]);
                q_reg[k][2] = pack_half2(o_reg[2 * k + 1][0], o_reg[2 * k + 1][1]);
                q_reg[k][3] = pack_half2(o_reg[2 * k + 1][2], o_reg[2 * k + 1][3]);
            }
            attend_same_kv_64(q_reg, o_reg, inv_l0, inv_l1, k_other, sk, length, buf0, buf1, tid, lane);
            __syncthreads();
            store_o_to_smem_scaled(reinterpret_cast<uint32_t*>(smem[0]), o_reg, inv_l0, inv_l1, warp_id, lane);
            __syncthreads();
            store_smem_gmem<64>(Out + stream * bo + (off + row0) * 128, reinterpret_cast<const uint4*>(smem[0]), valid_rows, tid);
        }
        return;
    } else {
        if (valid_rows >= 64) cp_load_full<64>(buf0, q_tile, sq, tid);
        else cp_load_pred<64>(buf0, q_tile, sq, valid_rows, q_safe, tid);
        cp_load_full<64>(buf1, W_q, 128, tid);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        load_a_from_smem(q_reg, buf0, warp_id, lane);
        __syncthreads();
        cp_load_full<64>(buf0, W_q + 64 * 128, 128, tid);
        cp_async_commit();

        gemm_16xN_k128_areg<8>(o_reg, q_reg, buf1, lane);
        cp_async_wait<0>();
        __syncthreads();

        const half* k_self = K + stream * bk + off * sk;
        if (length >= 64) cp_load_full<64>(buf1, k_self, sk, tid);
        else cp_load_pred<64>(buf1, k_self, sk, length, k_self, tid);
        cp_async_commit();

        gemm_16xN_k128_areg<8>(o_reg + 8, q_reg, buf0, lane);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q_reg[k][0] = pack_half2(o_reg[2 * k][0], o_reg[2 * k][1]);
            q_reg[k][1] = pack_half2(o_reg[2 * k][2], o_reg[2 * k][3]);
            q_reg[k][2] = pack_half2(o_reg[2 * k + 1][0], o_reg[2 * k + 1][1]);
            q_reg[k][3] = pack_half2(o_reg[2 * k + 1][2], o_reg[2 * k + 1][3]);
        }

        float inv_l0, inv_l1;
        attend_same_kv_64(q_reg, o_reg, inv_l0, inv_l1, k_self, sk, length, buf1, buf0, tid, lane);
        __syncthreads();
        cp_load_full<64>(buf0, W_merge, 128, tid);
        cp_async_commit();
        cp_load_full<64>(buf1, W_merge + 64 * 128, 128, tid);
        cp_async_commit();
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q_reg[k][0] = pack_half2(o_reg[2 * k][0] * inv_l0, o_reg[2 * k][1] * inv_l0);
            q_reg[k][1] = pack_half2(o_reg[2 * k][2] * inv_l1, o_reg[2 * k][3] * inv_l1);
            q_reg[k][2] = pack_half2(o_reg[2 * k + 1][0] * inv_l0, o_reg[2 * k + 1][1] * inv_l0);
            q_reg[k][3] = pack_half2(o_reg[2 * k + 1][2] * inv_l1, o_reg[2 * k + 1][3] * inv_l1);
        }
        cp_async_wait<1>();
        __syncthreads();

        gemm_16xN_k128_areg<8>(o_reg, q_reg, buf0, lane);
        cp_async_wait<0>();
        __syncthreads();

        if (valid_rows >= 64) cp_load_full<64>(buf0, q_tile, sq, tid);
        else cp_load_pred<64>(buf0, q_tile, sq, valid_rows, q_safe, tid);
        cp_async_commit();

        gemm_16xN_k128_areg<8>(o_reg + 8, q_reg, buf1, lane);

        float inv_std0, inv_std1;
        quad_layernorm_stats(o_reg, eps, inv_std0, inv_std1);

        cp_async_wait<0>();
        __syncthreads();

        int g = lane >> 2, t = lane & 3;
        int r0 = warp_id * 16 + g, r1 = r0 + 8;
        uint32_t lane_r = static_cast<uint32_t>(warp_id * 16 + (lane & 15));
        uint32_t lane_c0 = static_cast<uint32_t>((lane >> 4) ^ (lane & 7));
        uint32_t src_row_base = buf0 + lane_r * 256u;
        uint32_t* upd_smem_u32 = reinterpret_cast<uint32_t*>(smem[1]);
        const __half2* sc2 = reinterpret_cast<const __half2*>(ln_scale);
        const __half2* bi2 = reinterpret_cast<const __half2*>(ln_bias);

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t c_swz = static_cast<uint32_t>(2 * k) ^ lane_c0;
            uint32_t s0, s1, s2, s3;
            ldmatrix_x4(s0, s1, s2, s3, src_row_base + c_swz * 16u);
            int c0 = 2 * k, c1 = 2 * k + 1;
            float2 sc_a = __half22float2(sc2[c0 * 4 + t]), bi_a = __half22float2(bi2[c0 * 4 + t]);
            float2 sc_b = __half22float2(sc2[c1 * 4 + t]), bi_b = __half22float2(bi2[c1 * 4 + t]);
            float2 sr0 = unpack_half2(s0), sr1 = unpack_half2(s1), sr2 = unpack_half2(s2), sr3 = unpack_half2(s3);
            uint32_t u0 = pack_half2(__fmaf_rn(o_reg[c0][0] * inv_std0, sc_a.x, bi_a.x) + sr0.x, __fmaf_rn(o_reg[c0][1] * inv_std0, sc_a.y, bi_a.y) + sr0.y);
            uint32_t u1 = pack_half2(__fmaf_rn(o_reg[c0][2] * inv_std1, sc_a.x, bi_a.x) + sr1.x, __fmaf_rn(o_reg[c0][3] * inv_std1, sc_a.y, bi_a.y) + sr1.y);
            uint32_t u2 = pack_half2(__fmaf_rn(o_reg[c1][0] * inv_std0, sc_b.x, bi_b.x) + sr2.x, __fmaf_rn(o_reg[c1][1] * inv_std0, sc_b.y, bi_b.y) + sr2.y);
            uint32_t u3 = pack_half2(__fmaf_rn(o_reg[c1][2] * inv_std1, sc_b.x, bi_b.x) + sr3.x, __fmaf_rn(o_reg[c1][3] * inv_std1, sc_b.y, bi_b.y) + sr3.y);
            q_reg[k][0] = u0; q_reg[k][1] = u1; q_reg[k][2] = u2; q_reg[k][3] = u3;
            upd_smem_u32[(r0 * 16 + (c0 ^ g)) * 4 + t] = u0;
            upd_smem_u32[(r1 * 16 + (c0 ^ g)) * 4 + t] = u1;
            upd_smem_u32[(r0 * 16 + (c1 ^ g)) * 4 + t] = u2;
            upd_smem_u32[(r1 * 16 + (c1 ^ g)) * 4 + t] = u3;
        }
        __syncthreads();

        cp_load_full<64>(buf0, W_cross, 128, tid);
        cp_async_commit();
        store_smem_gmem<64>(Updated + stream * bo + (off + row0) * 128, reinterpret_cast<const uint4*>(smem[1]), valid_rows, tid);
        cp_async_wait<0>();
        __syncthreads();

        cp_load_full<64>(buf1, W_cross + 64 * 128, 128, tid);
        cp_async_commit();
        gemm_16xN_k128_areg<8>(o_reg, q_reg, buf0, lane);
        cp_async_wait<0>();
        __syncthreads();

        if constexpr (PAIRED) {
            const half* k_other = K + other * bk + off * sk;
            if (length >= 64) cp_load_full<64>(buf0, k_other, sk, tid);
            else cp_load_pred<64>(buf0, k_other, sk, length, k_other, tid);
            cp_async_commit();
        }
        gemm_16xN_k128_areg<8>(o_reg + 8, q_reg, buf1, lane);

        if constexpr (!PAIRED) {
            __syncthreads();
            store_o_to_smem_scaled(reinterpret_cast<uint32_t*>(smem[0]), o_reg, 1.0f, 1.0f, warp_id, lane);
            __syncthreads();
            store_smem_gmem<64>(Out + stream * bo + (off + row0) * 128, reinterpret_cast<const uint4*>(smem[0]), valid_rows, tid);
        } else {
            const half* k_other = K + other * bk + off * sk;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                q_reg[k][0] = pack_half2(o_reg[2 * k][0], o_reg[2 * k][1]);
                q_reg[k][1] = pack_half2(o_reg[2 * k][2], o_reg[2 * k][3]);
                q_reg[k][2] = pack_half2(o_reg[2 * k + 1][0], o_reg[2 * k + 1][1]);
                q_reg[k][3] = pack_half2(o_reg[2 * k + 1][2], o_reg[2 * k + 1][3]);
            }
            attend_same_kv_64(q_reg, o_reg, inv_l0, inv_l1, k_other, sk, length, buf0, buf1, tid, lane);
            __syncthreads();
            store_o_to_smem_scaled(reinterpret_cast<uint32_t*>(smem[0]), o_reg, inv_l0, inv_l1, warp_id, lane);
            __syncthreads();
            store_smem_gmem<64>(Out + stream * bo + (off + row0) * 128, reinterpret_cast<const uint4*>(smem[0]), valid_rows, tid);
        }
    }
}

// ============================================================================
// Body B: V3-C 32x64 Folded Tile (4 warps = 2M x 2KV, 32 KB SMEM, 3 CTAs/SM)
// Recomputes global pointers from const-mem kernel args to stay <= 168 regs (0 B spill!)
// ============================================================================
template <bool CROSS, bool PAIRED>
__device__ __forceinline__ void folded_body_32x64(
    const half* __restrict__ Q, const half* __restrict__ K,
    half* __restrict__ Out, half* __restrict__ Updated,
    const half* __restrict__ W_q, const half* __restrict__ W_merge,
    const half* __restrict__ ln_scale, const half* __restrict__ ln_bias,
    const half* __restrict__ W_cross,
    int stream, int other, int off, int row0,
    int64_t bq, int64_t bk, int64_t bo,
    int sq, int sk, int length, int valid_rows, float eps,
    half smem[2][64 * 128], int tid, int warp_m, int warp_kv, int lane
) {
    uint32_t buf0 = smem_u32(smem[0]);
    uint32_t buf1 = smem_u32(smem[1]);
    uint32_t q_reg[8][4];

    if constexpr (CROSS) {
        const half* q_tile = Q + stream * bq + static_cast<int64_t>(off + row0) * sq;
        const half* k_base = K + other * bk + static_cast<int64_t>(off) * sk;
        if (valid_rows >= 32) cp_load_full<32>(buf0, q_tile, sq, tid);
        else cp_load_pred<32>(buf0, q_tile, sq, valid_rows, q_tile, tid);
        if (length >= 64) cp_load_full<64>(buf1, k_base, sk, tid);
        else cp_load_pred<64>(buf1, k_base, sk, length, K, tid);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
        load_a_from_smem(q_reg, buf0, warp_m, lane);
        __syncthreads();

        attend_same_kv_32x64(q_reg, k_base, K, sk, length, smem, tid, warp_m, warp_kv, lane);
        store_smem_gmem<32>(Out + stream * bo + static_cast<int64_t>(off + row0) * 128, reinterpret_cast<const uint4*>(smem[1]), valid_rows, tid);
        return;
    } else {
        // Step 1: Load X (32x128) -> q_reg, then Q_proj = X @ W_q^T (all 4 warps = 2M x 2N!)
        {
            const half* q_safe = Q + stream * bq + static_cast<int64_t>(off) * sq;
            if (valid_rows >= 32) cp_load_full<32>(buf0, q_safe + static_cast<int64_t>(row0) * sq, sq, tid);
            else cp_load_pred<32>(buf0, q_safe + static_cast<int64_t>(row0) * sq, sq, valid_rows, q_safe, tid);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
            load_a_from_smem(q_reg, buf0, warp_m, lane);
            __syncthreads();

            cp_load_full<64>(buf0, W_q, 128, tid);
            cp_load_full<64>(buf1, W_q + 64 * 128, 128, tid);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            float acc[8][4];
            gemm_16xN_k128_areg<8>(acc, q_reg, warp_kv ? buf1 : buf0, lane);
            __syncthreads();

            store_acc8_to_smem_32x128(reinterpret_cast<uint32_t*>(smem[0]), acc, warp_m, warp_kv, lane);
        }
        // Overlap K_self[0] load into smem[1] with Q_proj SMEM -> reg reload
        {
            const half* k_self = K + stream * bk + static_cast<int64_t>(off) * sk;
            if (length >= 64) cp_load_full<64>(buf1, k_self, sk, tid);
            else cp_load_pred<64>(buf1, k_self, sk, length, K, tid);
            cp_async_commit();
            __syncthreads();
            load_a_from_smem(q_reg, buf0, warp_m, lane);

            // Step 2: Self-Attention (32x64, outputs O swizzled in smem[1][0..8KB])
            attend_same_kv_32x64(q_reg, k_self, K, sk, length, smem, tid, warp_m, warp_kv, lane);
        }

        // Step 3: Load O -> q_reg, Merge = O @ W_merge^T, two-pass FP32 LayerNorm + residual X
        load_a_from_smem(q_reg, buf1, warp_m, lane);
        __syncthreads();

        cp_load_full<64>(buf0, W_merge, 128, tid);
        cp_load_full<64>(buf1, W_merge + 64 * 128, 128, tid);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        {
            float acc[8][4];
            gemm_16xN_k128_areg<8>(acc, q_reg, warp_kv ? buf1 : buf0, lane);
            __syncthreads();

            const half* q_safe = Q + stream * bq + static_cast<int64_t>(off) * sq;
            if (valid_rows >= 32) cp_load_full<32>(buf0, q_safe + static_cast<int64_t>(row0) * sq, sq, tid);
            else cp_load_pred<32>(buf0, q_safe + static_cast<int64_t>(row0) * sq, sq, valid_rows, q_safe, tid);
            cp_async_commit();

            // Parallel 2-warp exact two-pass FP32 LayerNorm across cols 0..63 & 64..127
            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                sum0 += acc[c][0] + acc[c][1];
                sum1 += acc[c][2] + acc[c][3];
            }
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);

            float* ln_smem = reinterpret_cast<float*>(smem[1] + 4096); // byte offset 8 KB
            int g = lane >> 2, t = lane & 3;
            int r0 = warp_m * 16 + g, r1 = r0 + 8;
            if (t == 0) {
                ln_smem[warp_kv * 32 + r0] = sum0;
                ln_smem[warp_kv * 32 + r1] = sum1;
            }
            __syncthreads();

            float mean0 = (ln_smem[r0] + ln_smem[32 + r0]) * (1.0f / 128.0f);
            float mean1 = (ln_smem[r1] + ln_smem[32 + r1]) * (1.0f / 128.0f);
            float var0 = 0.0f, var1 = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                acc[c][0] -= mean0; acc[c][1] -= mean0;
                acc[c][2] -= mean1; acc[c][3] -= mean1;
                var0 = __fmaf_rn(acc[c][0], acc[c][0], var0);
                var0 = __fmaf_rn(acc[c][1], acc[c][1], var0);
                var1 = __fmaf_rn(acc[c][2], acc[c][2], var1);
                var1 = __fmaf_rn(acc[c][3], acc[c][3], var1);
            }
            var0 += __shfl_xor_sync(0xffffffff, var0, 1);
            var0 += __shfl_xor_sync(0xffffffff, var0, 2);
            var1 += __shfl_xor_sync(0xffffffff, var1, 1);
            var1 += __shfl_xor_sync(0xffffffff, var1, 2);
            if (t == 0) {
                ln_smem[64 + warp_kv * 32 + r0] = var0;
                ln_smem[64 + warp_kv * 32 + r1] = var1;
            }
            cp_async_wait<0>();
            __syncthreads();

            float inv_std0 = rsqrt_nr((ln_smem[64 + r0] + ln_smem[96 + r0]) * (1.0f / 128.0f) + eps);
            float inv_std1 = rsqrt_nr((ln_smem[64 + r1] + ln_smem[96 + r1]) * (1.0f / 128.0f) + eps);

            uint32_t lane_r = static_cast<uint32_t>(warp_m * 16 + (lane & 15));
            uint32_t lane_c0 = static_cast<uint32_t>((lane >> 4) ^ (lane & 7));
            uint32_t src_row_base = buf0 + lane_r * 256u;
            uint32_t* upd_smem_u32 = reinterpret_cast<uint32_t*>(smem[1]);
            const __half2* sc2 = reinterpret_cast<const __half2*>(ln_scale);
            const __half2* bi2 = reinterpret_cast<const __half2*>(ln_bias);
            int k_base = warp_kv * 4;

#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int kg = k_base + k;
                uint32_t c_swz = static_cast<uint32_t>(2 * kg) ^ lane_c0;
                uint32_t s0, s1, s2, s3;
                ldmatrix_x4(s0, s1, s2, s3, src_row_base + c_swz * 16u);
                int c0 = 2 * k, c1 = 2 * k + 1;
                int g0 = 2 * kg, g1 = 2 * kg + 1;
                float2 sc_a = __half22float2(sc2[g0 * 4 + t]), bi_a = __half22float2(bi2[g0 * 4 + t]);
                float2 sc_b = __half22float2(sc2[g1 * 4 + t]), bi_b = __half22float2(bi2[g1 * 4 + t]);
                float2 sr0 = unpack_half2(s0), sr1 = unpack_half2(s1), sr2 = unpack_half2(s2), sr3 = unpack_half2(s3);
                uint32_t u0 = pack_half2(__fmaf_rn(acc[c0][0] * inv_std0, sc_a.x, bi_a.x) + sr0.x, __fmaf_rn(acc[c0][1] * inv_std0, sc_a.y, bi_a.y) + sr0.y);
                uint32_t u1 = pack_half2(__fmaf_rn(acc[c0][2] * inv_std1, sc_a.x, bi_a.x) + sr1.x, __fmaf_rn(acc[c0][3] * inv_std1, sc_a.y, bi_a.y) + sr1.y);
                uint32_t u2 = pack_half2(__fmaf_rn(acc[c1][0] * inv_std0, sc_b.x, bi_b.x) + sr2.x, __fmaf_rn(acc[c1][1] * inv_std0, sc_b.y, bi_b.y) + sr2.y);
                uint32_t u3 = pack_half2(__fmaf_rn(acc[c1][2] * inv_std1, sc_b.x, bi_b.x) + sr3.x, __fmaf_rn(acc[c1][3] * inv_std1, sc_b.y, bi_b.y) + sr3.y);
                upd_smem_u32[(r0 * 16 + (g0 ^ g)) * 4 + t] = u0;
                upd_smem_u32[(r1 * 16 + (g0 ^ g)) * 4 + t] = u1;
                upd_smem_u32[(r0 * 16 + (g1 ^ g)) * 4 + t] = u2;
                upd_smem_u32[(r1 * 16 + (g1 ^ g)) * 4 + t] = u3;
            }
        }
        __syncthreads();

        store_smem_gmem<32>(Updated + stream * bo + static_cast<int64_t>(off + row0) * 128, reinterpret_cast<const uint4*>(smem[1]), valid_rows, tid);
        load_a_from_smem(q_reg, buf1, warp_m, lane);
        __syncthreads();

        // Step 4: Q_cross = Updated @ W_cross^T (all 4 warps = 2M x 2N)
        cp_load_full<64>(buf0, W_cross, 128, tid);
        cp_load_full<64>(buf1, W_cross + 64 * 128, 128, tid);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        {
            float acc[8][4];
            gemm_16xN_k128_areg<8>(acc, q_reg, warp_kv ? buf1 : buf0, lane);
            __syncthreads();
            store_acc8_to_smem_32x128(reinterpret_cast<uint32_t*>(smem[0]), acc, warp_m, warp_kv, lane);
        }

        __syncthreads();
        store_smem_gmem<32>(Out + stream * bo + static_cast<int64_t>(off + row0) * 128, reinterpret_cast<const uint4*>(smem[0]), valid_rows, tid);
    }
}

// Dedicated single-pointer in-place cross-attention bodies (zero __restrict__ aliasing UB!)
__device__ __forceinline__ void folded_body_64_cross_inplace(
    half* __restrict__ Q_Out, const half* __restrict__ K,
    int stream, int other, int64_t off, int row0,
    int64_t bo, int64_t bk,
    int sk, int length, int valid_rows,
    half smem[2][64 * 128], int tid, int warp_id, int lane
) {
    uint32_t buf0 = smem_u32(smem[0]);
    uint32_t buf1 = smem_u32(smem[1]);
    uint32_t q_reg[8][4];
    float o_reg[16][4];

    half* q_safe = Q_Out + stream * bo + off * 128;
    half* q_tile = q_safe + static_cast<int64_t>(row0) * 128;
    const half* k_base = K + other * bk + off * sk;
    if (valid_rows >= 64) cp_load_full<64>(buf0, q_tile, 128, tid);
    else cp_load_pred<64>(buf0, q_tile, 128, valid_rows, q_safe, tid);
    if (length >= 64) cp_load_full<64>(buf1, k_base, sk, tid);
    else cp_load_pred<64>(buf1, k_base, sk, length, k_base, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    load_a_from_smem(q_reg, buf0, warp_id, lane);
    __syncthreads();

    float inv_l0, inv_l1;
    attend_same_kv_64(q_reg, o_reg, inv_l0, inv_l1, k_base, sk, length, buf1, buf0, tid, lane);
    __syncthreads();
    store_o_to_smem_scaled(reinterpret_cast<uint32_t*>(smem[0]), o_reg, inv_l0, inv_l1, warp_id, lane);
    __syncthreads();
    store_smem_gmem<64>(q_tile, reinterpret_cast<const uint4*>(smem[0]), valid_rows, tid);
}

__device__ __forceinline__ void folded_body_32x64_cross_inplace(
    half* __restrict__ Q_Out, const half* __restrict__ K,
    int stream, int other, int off, int row0,
    int64_t bo, int64_t bk,
    int sk, int length, int valid_rows,
    half smem[2][64 * 128], int tid, int warp_m, int warp_kv, int lane
) {
    uint32_t buf0 = smem_u32(smem[0]);
    uint32_t buf1 = smem_u32(smem[1]);
    uint32_t q_reg[8][4];

    half* q_tile = Q_Out + stream * bo + static_cast<int64_t>(off + row0) * 128;
    const half* k_base = K + other * bk + static_cast<int64_t>(off) * sk;
    if (valid_rows >= 32) cp_load_full<32>(buf0, q_tile, 128, tid);
    else cp_load_pred<32>(buf0, q_tile, 128, valid_rows, q_tile, tid);
    if (length >= 64) cp_load_full<64>(buf1, k_base, sk, tid);
    else cp_load_pred<64>(buf1, k_base, sk, length, K, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    load_a_from_smem(q_reg, buf0, warp_m, lane);
    __syncthreads();

    attend_same_kv_32x64(q_reg, k_base, K, sk, length, smem, tid, warp_m, warp_kv, lane);
    store_smem_gmem<32>(q_tile, reinterpret_cast<const uint4*>(smem[1]), valid_rows, tid);
}

// ============================================================================
// Kernels: V3-A / V9 64x64 Uniform & Ragged (2 CTAs/SM, 32 KB static SMEM)
// ============================================================================
template <bool CROSS, bool PAIRED, bool LDG_W = false>
__global__ void __launch_bounds__(128, 2)
kernel_folded_uniform_64(
    const half* __restrict__ Q, const half* __restrict__ K,
    half* __restrict__ Out, half* __restrict__ Updated,
    const half* __restrict__ W_q, const half* __restrict__ W_merge,
    const half* __restrict__ ln_scale, const half* __restrict__ ln_bias,
    const half* __restrict__ W_cross,
    int streams, int win_len,
    int64_t bq, int64_t bk, int64_t bo, int sq, int sk, float eps
) {
    __shared__ alignas(128) half smem[2][64 * 128];
    int row0 = blockIdx.x * 64, s_idx = blockIdx.y, win = blockIdx.z;
    int stream = (streams == 4) ? (((s_idx & 1) << 1) + (s_idx >> 1)) : s_idx;
    int other = (streams > 1) ? (stream ^ (streams >> 1)) : 0;
    int valid_rows = min(64, win_len - row0);
    if (valid_rows <= 0) return;

    int64_t off = static_cast<int64_t>(win) * win_len;
    folded_body_64<CROSS, PAIRED, LDG_W>(
        Q, K, Out, Updated, W_q, W_merge, ln_scale, ln_bias, W_cross,
        stream, other, off, row0, bq, bk, bo, sq, sk, win_len, valid_rows, eps,
        smem, threadIdx.x, threadIdx.x >> 5, threadIdx.x & 31
    );
}

template <bool CROSS, bool PAIRED, bool LDG_W = false>
__global__ void __launch_bounds__(128, 2)
kernel_folded_ragged_64(
    const half* __restrict__ Q, const half* __restrict__ K,
    half* __restrict__ Out, half* __restrict__ Updated,
    const int32_t* __restrict__ Meta,
    const half* __restrict__ W_q, const half* __restrict__ W_merge,
    const half* __restrict__ ln_scale, const half* __restrict__ ln_bias,
    const half* __restrict__ W_cross,
    int streams, int num_tiles,
    int64_t bq, int64_t bk, int64_t bo, int sq, int sk, float eps
) {
    __shared__ alignas(128) half smem[2][64 * 128];
    int s_idx = blockIdx.x, tile_idx = blockIdx.y;
    int stream = (streams == 4) ? (((s_idx & 1) << 1) + (s_idx >> 1)) : s_idx;
    int other = (streams > 1) ? (stream ^ (streams >> 1)) : 0;

    int off = Meta[tile_idx];
    int length = Meta[num_tiles + tile_idx];
    int row0 = Meta[2 * num_tiles + tile_idx];
    int valid_rows = min(64, length - row0);
    if (valid_rows <= 0) return;

    folded_body_64<CROSS, PAIRED, LDG_W>(
        Q, K, Out, Updated, W_q, W_merge, ln_scale, ln_bias, W_cross,
        stream, other, static_cast<int64_t>(off), row0, bq, bk, bo, sq, sk, length, valid_rows, eps,
        smem, threadIdx.x, threadIdx.x >> 5, threadIdx.x & 31
    );
}

// ============================================================================
// Kernels: V3-C 32x64 Uniform & Ragged (3 CTAs/SM = 12w/SM, 32 KB static SMEM)
// ============================================================================
template <bool CROSS, bool PAIRED>
__global__ void __launch_bounds__(128, 3)
kernel_folded_uniform_32x64(
    const half* __restrict__ Q, const half* __restrict__ K,
    half* __restrict__ Out, half* __restrict__ Updated,
    const half* __restrict__ W_q, const half* __restrict__ W_merge,
    const half* __restrict__ ln_scale, const half* __restrict__ ln_bias,
    const half* __restrict__ W_cross,
    int streams, int win_len,
    int64_t bq, int64_t bk, int64_t bo, int sq, int sk, float eps
) {
    __shared__ alignas(128) half smem[2][64 * 128];
    int row0 = blockIdx.x * 32, s_idx = blockIdx.y, win = blockIdx.z;
    int stream = (streams == 4) ? (((s_idx & 1) << 1) + (s_idx >> 1)) : s_idx;
    int other = (streams > 1) ? (stream ^ (streams >> 1)) : 0;
    int valid_rows = min(32, win_len - row0);
    if (valid_rows <= 0) return;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int off = win * win_len;
    folded_body_32x64<CROSS, PAIRED>(
        Q, K, Out, Updated, W_q, W_merge, ln_scale, ln_bias, W_cross,
        stream, other, off, row0, bq, bk, bo, sq, sk, win_len, valid_rows, eps,
        smem, tid, warp_id & 1, warp_id >> 1, lane
    );
}

template <bool CROSS, bool PAIRED>
__global__ void __launch_bounds__(128, 3)
kernel_folded_ragged_32x64(
    const half* __restrict__ Q, const half* __restrict__ K,
    half* __restrict__ Out, half* __restrict__ Updated,
    const int32_t* __restrict__ Meta,
    const half* __restrict__ W_q, const half* __restrict__ W_merge,
    const half* __restrict__ ln_scale, const half* __restrict__ ln_bias,
    const half* __restrict__ W_cross,
    int streams, int num_tiles,
    int64_t bq, int64_t bk, int64_t bo, int sq, int sk, float eps
) {
    __shared__ alignas(128) half smem[2][64 * 128];
    int s_idx = blockIdx.x;
    int tile_idx = blockIdx.y >> 1;
    int half_idx = blockIdx.y & 1;
    int stream = (streams == 4) ? (((s_idx & 1) << 1) + (s_idx >> 1)) : s_idx;
    int other = (streams > 1) ? (stream ^ (streams >> 1)) : 0;

    int off = Meta[tile_idx];
    int length = Meta[num_tiles + tile_idx];
    int row0 = Meta[2 * num_tiles + tile_idx] + half_idx * 32;
    int valid_rows = min(32, length - row0);
    if (valid_rows <= 0) return;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    folded_body_32x64<CROSS, PAIRED>(
        Q, K, Out, Updated, W_q, W_merge, ln_scale, ln_bias, W_cross,
        stream, other, off, row0, bq, bk, bo, sq, sk, length, valid_rows, eps,
        smem, tid, warp_id & 1, warp_id >> 1, lane
    );
}

// Dedicated single-pointer in-place cross-attention kernels (no aliased __restrict__ Q/Out!)
__global__ void __launch_bounds__(128, 2)
kernel_folded_uniform_64_cross_inplace(
    half* __restrict__ Q_Out, const half* __restrict__ K,
    int streams, int win_len,
    int64_t bo, int64_t bk, int sk
) {
    __shared__ alignas(128) half smem[2][64 * 128];
    int row0 = blockIdx.x * 64, s_idx = blockIdx.y, win = blockIdx.z;
    int stream = (streams == 4) ? (((s_idx & 1) << 1) + (s_idx >> 1)) : s_idx;
    int other = (streams > 1) ? (stream ^ (streams >> 1)) : 0;
    int valid_rows = min(64, win_len - row0);
    if (valid_rows <= 0) return;

    int64_t off = static_cast<int64_t>(win) * win_len;
    folded_body_64_cross_inplace(
        Q_Out, K, stream, other, off, row0, bo, bk, sk, win_len, valid_rows,
        smem, threadIdx.x, threadIdx.x >> 5, threadIdx.x & 31
    );
}

__global__ void __launch_bounds__(128, 2)
kernel_folded_ragged_64_cross_inplace(
    half* __restrict__ Q_Out, const half* __restrict__ K,
    const int32_t* __restrict__ Meta,
    int streams, int num_tiles,
    int64_t bo, int64_t bk, int sk
) {
    __shared__ alignas(128) half smem[2][64 * 128];
    int s_idx = blockIdx.x, tile_idx = blockIdx.y;
    int stream = (streams == 4) ? (((s_idx & 1) << 1) + (s_idx >> 1)) : s_idx;
    int other = (streams > 1) ? (stream ^ (streams >> 1)) : 0;

    int off = Meta[tile_idx];
    int length = Meta[num_tiles + tile_idx];
    int row0 = Meta[2 * num_tiles + tile_idx];
    int valid_rows = min(64, length - row0);
    if (valid_rows <= 0) return;

    folded_body_64_cross_inplace(
        Q_Out, K, stream, other, static_cast<int64_t>(off), row0, bo, bk, sk, length, valid_rows,
        smem, threadIdx.x, threadIdx.x >> 5, threadIdx.x & 31
    );
}

__global__ void __launch_bounds__(128, 3)
kernel_folded_uniform_32x64_cross_inplace(
    half* __restrict__ Q_Out, const half* __restrict__ K,
    int streams, int win_len,
    int64_t bo, int64_t bk, int sk
) {
    __shared__ alignas(128) half smem[2][64 * 128];
    int row0 = blockIdx.x * 32, s_idx = blockIdx.y, win = blockIdx.z;
    int stream = (streams == 4) ? (((s_idx & 1) << 1) + (s_idx >> 1)) : s_idx;
    int other = (streams > 1) ? (stream ^ (streams >> 1)) : 0;
    int valid_rows = min(32, win_len - row0);
    if (valid_rows <= 0) return;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int off = win * win_len;
    folded_body_32x64_cross_inplace(
        Q_Out, K, stream, other, off, row0, bo, bk, sk, win_len, valid_rows,
        smem, tid, warp_id & 1, warp_id >> 1, lane
    );
}

__global__ void __launch_bounds__(128, 3)
kernel_folded_ragged_32x64_cross_inplace(
    half* __restrict__ Q_Out, const half* __restrict__ K,
    const int32_t* __restrict__ Meta,
    int streams, int num_tiles,
    int64_t bo, int64_t bk, int sk
) {
    __shared__ alignas(128) half smem[2][64 * 128];
    int s_idx = blockIdx.x;
    int tile_idx = blockIdx.y >> 1;
    int half_idx = blockIdx.y & 1;
    int stream = (streams == 4) ? (((s_idx & 1) << 1) + (s_idx >> 1)) : s_idx;
    int other = (streams > 1) ? (stream ^ (streams >> 1)) : 0;

    int off = Meta[tile_idx];
    int length = Meta[num_tiles + tile_idx];
    int row0 = Meta[2 * num_tiles + tile_idx] + half_idx * 32;
    int valid_rows = min(32, length - row0);
    if (valid_rows <= 0) return;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    folded_body_32x64_cross_inplace(
        Q_Out, K, stream, other, off, row0, bo, bk, sk, length, valid_rows,
        smem, tid, warp_id & 1, warp_id >> 1, lane
    );
}

// ============================================================================
// Endpoint Cross Attention: 64x64 (Fine / separate KV) & 32x64 (Coarse SAME_KV)
// ============================================================================
template <bool SAME_KV>
__global__ void __launch_bounds__(128, 2)
kernel_endpoint_64(
    const half* __restrict__ q0, const half* __restrict__ q1,
    const half* __restrict__ q2, const half* __restrict__ q3,
    const half* __restrict__ k0, const half* __restrict__ k1,
    const half* __restrict__ k2, const half* __restrict__ k3,
    const half* __restrict__ v0, const half* __restrict__ v1,
    const half* __restrict__ v2, const half* __restrict__ v3,
    half* __restrict__ Out, int streams, int win_len, int64_t bo
) {
    __shared__ alignas(128) half smem[2][64 * 128];
    int row0 = blockIdx.x * 64, s_idx = blockIdx.y, win = blockIdx.z;
    int stream = (streams == 4) ? (((s_idx & 1) << 1) + (s_idx >> 1)) : s_idx;
    int target = (streams > 1) ? (stream ^ (streams >> 1)) : stream;
    int valid_rows = min(64, win_len - row0);
    if (valid_rows <= 0) return;

    int64_t off = static_cast<int64_t>(win) * win_len;
    const half* q_safe = pick4(stream, q0, q1, q2, q3) + off * 128;
    const half* k_base = pick4(target, k0, k1, k2, k3) + off * 128;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    uint32_t buf0 = smem_u32(smem[0]), buf1 = smem_u32(smem[1]);

    if (valid_rows >= 64) cp_load_full<64>(buf0, q_safe + row0 * 128, 128, tid);
    else cp_load_pred<64>(buf0, q_safe + row0 * 128, 128, valid_rows, q_safe, tid);
    if constexpr (SAME_KV) {
        if (win_len >= 64) cp_load_full<64>(buf1, k_base, 128, tid);
        else cp_load_pred<64>(buf1, k_base, 128, win_len, k_base, tid);
    }
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();

    uint32_t q_reg[8][4];
    load_a_from_smem(q_reg, buf0, warp_id, lane);
    __syncthreads();

    float o_reg[16][4], inv_l0, inv_l1;
    if constexpr (SAME_KV) {
        attend_same_kv_64(q_reg, o_reg, inv_l0, inv_l1, k_base, 128, win_len, buf1, buf0, tid, lane);
    } else {
        const half* v_base = pick4(target, v0, v1, v2, v3) + off * 128;
        attend_separate_kv_64(q_reg, o_reg, inv_l0, inv_l1, k_base, v_base, 128, 128, win_len, buf0, buf1, tid, lane);
    }
    __syncthreads();
    store_o_to_smem_scaled(reinterpret_cast<uint32_t*>(smem[0]), o_reg, inv_l0, inv_l1, warp_id, lane);
    __syncthreads();
    store_smem_gmem<64>(Out + stream * bo + (off + row0) * 128, reinterpret_cast<const uint4*>(smem[0]), valid_rows, tid);
}

__global__ void __launch_bounds__(128, 3)
kernel_endpoint_32x64(
    const half* __restrict__ q0, const half* __restrict__ q1,
    const half* __restrict__ q2, const half* __restrict__ q3,
    const half* __restrict__ k0, const half* __restrict__ k1,
    const half* __restrict__ k2, const half* __restrict__ k3,
    half* __restrict__ Out, int streams, int win_len, int64_t bo
) {
    __shared__ alignas(128) half smem[2][64 * 128];
    int row0 = blockIdx.x * 32, s_idx = blockIdx.y, win = blockIdx.z;
    int stream = (streams == 4) ? (((s_idx & 1) << 1) + (s_idx >> 1)) : s_idx;
    int target = (streams > 1) ? (stream ^ (streams >> 1)) : stream;
    int valid_rows = min(32, win_len - row0);
    if (valid_rows <= 0) return;

    int64_t off = static_cast<int64_t>(win) * win_len;
    const half* q_safe = pick4(stream, q0, q1, q2, q3) + off * 128;
    const half* k_base = pick4(target, k0, k1, k2, k3) + off * 128;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int warp_m = warp_id & 1, warp_kv = warp_id >> 1;
    uint32_t buf0 = smem_u32(smem[0]), buf1 = smem_u32(smem[1]);

    if (valid_rows >= 32) cp_load_full<32>(buf0, q_safe + row0 * 128, 128, tid);
    else cp_load_pred<32>(buf0, q_safe + row0 * 128, 128, valid_rows, q_safe, tid);
    if (win_len >= 64) cp_load_full<64>(buf1, k_base, 128, tid);
    else cp_load_pred<64>(buf1, k_base, 128, win_len, k_base, tid);
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();

    uint32_t q_reg[8][4];
    load_a_from_smem(q_reg, buf0, warp_m, lane);
    __syncthreads();

    attend_same_kv_32x64(q_reg, k_base, k0, 128, win_len, smem, tid, warp_m, warp_kv, lane);
    store_smem_gmem<32>(Out + stream * bo + (off + row0) * 128, reinterpret_cast<const uint4*>(smem[1]), valid_rows, tid);
}

// ============================================================================
// Dense Tiled Unshifted Attention: 64x64 (Fine / sep-KV) & 32x64 (Coarse SAME_KV)
// ============================================================================
template <bool SAME_KV>
__global__ void __launch_bounds__(128, 2)
kernel_dense_tiled_64(
    const half* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
    half* __restrict__ Out,
    int streams, int win_len,
    int64_t bq, int64_t bk, int64_t bv, int64_t bo,
    int sq, int sk, int sv, int swap
) {
    __shared__ alignas(128) half smem[2][64 * 128];
    int row0 = blockIdx.x * 64, s_idx = blockIdx.y, win = blockIdx.z;
    int stream = (streams == 4) ? (((s_idx & 1) << 1) + (s_idx >> 1)) : s_idx;
    int target = (swap && streams > 1) ? (stream ^ (streams >> 1)) : stream;
    int valid_rows = min(64, win_len - row0);
    if (valid_rows <= 0) return;

    int64_t off = static_cast<int64_t>(win) * win_len;
    const half* q_safe = Q + stream * bq + off * sq;
    const half* k_base = K + target * bk + off * sk;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    uint32_t buf0 = smem_u32(smem[0]), buf1 = smem_u32(smem[1]);

    if (valid_rows >= 64) cp_load_full<64>(buf0, q_safe + static_cast<int64_t>(row0) * sq, sq, tid);
    else cp_load_pred<64>(buf0, q_safe + static_cast<int64_t>(row0) * sq, sq, valid_rows, q_safe, tid);
    if constexpr (SAME_KV) {
        if (win_len >= 64) cp_load_full<64>(buf1, k_base, sk, tid);
        else cp_load_pred<64>(buf1, k_base, sk, win_len, k_base, tid);
    }
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();

    uint32_t q_reg[8][4];
    load_a_from_smem(q_reg, buf0, warp_id, lane);
    __syncthreads();

    float o_reg[16][4], inv_l0, inv_l1;
    if constexpr (SAME_KV) {
        attend_same_kv_64(q_reg, o_reg, inv_l0, inv_l1, k_base, sk, win_len, buf1, buf0, tid, lane);
    } else {
        const half* v_base = V + target * bv + off * sv;
        attend_separate_kv_64(q_reg, o_reg, inv_l0, inv_l1, k_base, v_base, sk, sv, win_len, buf0, buf1, tid, lane);
    }
    __syncthreads();
    store_o_to_smem_scaled(reinterpret_cast<uint32_t*>(smem[0]), o_reg, inv_l0, inv_l1, warp_id, lane);
    __syncthreads();
    store_smem_gmem<64>(Out + stream * bo + (off + row0) * 128, reinterpret_cast<const uint4*>(smem[0]), valid_rows, tid);
}

__global__ void __launch_bounds__(128, 3)
kernel_dense_tiled_32x64(
    const half* __restrict__ Q, const half* __restrict__ K,
    half* __restrict__ Out,
    int streams, int win_len,
    int64_t bq, int64_t bk, int64_t bo,
    int sq, int sk, int swap
) {
    __shared__ alignas(128) half smem[2][64 * 128];
    int row0 = blockIdx.x * 32, s_idx = blockIdx.y, win = blockIdx.z;
    int stream = (streams == 4) ? (((s_idx & 1) << 1) + (s_idx >> 1)) : s_idx;
    int target = (swap && streams > 1) ? (stream ^ (streams >> 1)) : stream;
    int valid_rows = min(32, win_len - row0);
    if (valid_rows <= 0) return;

    int64_t off = static_cast<int64_t>(win) * win_len;
    const half* q_safe = Q + stream * bq + off * sq;
    const half* k_base = K + target * bk + off * sk;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int warp_m = warp_id & 1, warp_kv = warp_id >> 1;
    uint32_t buf0 = smem_u32(smem[0]), buf1 = smem_u32(smem[1]);

    if (valid_rows >= 32) cp_load_full<32>(buf0, q_safe + static_cast<int64_t>(row0) * sq, sq, tid);
    else cp_load_pred<32>(buf0, q_safe + static_cast<int64_t>(row0) * sq, sq, valid_rows, q_safe, tid);
    if (win_len >= 64) cp_load_full<64>(buf1, k_base, sk, tid);
    else cp_load_pred<64>(buf1, k_base, sk, win_len, k_base, tid);
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();

    uint32_t q_reg[8][4];
    load_a_from_smem(q_reg, buf0, warp_m, lane);
    __syncthreads();

    attend_same_kv_32x64(q_reg, k_base, K, sk, win_len, smem, tid, warp_m, warp_kv, lane);
    store_smem_gmem<32>(Out + stream * bo + (off + row0) * 128, reinterpret_cast<const uint4*>(smem[1]), valid_rows, tid);
}

static void configure_attributes_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto cfg_max_smem = [](const void* fn) {
            // 100 KB SMEM carveout guarantees 2 CTAs/SM (64 KB) for 64x64 and 3 CTAs/SM (96 KB) for 32x64
            // without hitting SM89's 1 KB driver reservation on the default 64 KB carveout.
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        };
        cfg_max_smem((const void*)kernel_folded_uniform_64<false, false, false>);
        cfg_max_smem((const void*)kernel_folded_uniform_64<false, true, false>);
        cfg_max_smem((const void*)kernel_folded_uniform_64<true, false, false>);
        cfg_max_smem((const void*)kernel_folded_uniform_64<false, false, true>);
        cfg_max_smem((const void*)kernel_folded_uniform_64_cross_inplace);
        cfg_max_smem((const void*)kernel_folded_ragged_64<false, false, false>);
        cfg_max_smem((const void*)kernel_folded_ragged_64<false, true, false>);
        cfg_max_smem((const void*)kernel_folded_ragged_64<true, false, false>);
        cfg_max_smem((const void*)kernel_folded_ragged_64<false, false, true>);
        cfg_max_smem((const void*)kernel_folded_ragged_64_cross_inplace);
        cfg_max_smem((const void*)kernel_endpoint_64<true>);
        cfg_max_smem((const void*)kernel_endpoint_64<false>);
        cfg_max_smem((const void*)kernel_dense_tiled_64<true>);
        cfg_max_smem((const void*)kernel_dense_tiled_64<false>);

        cfg_max_smem((const void*)kernel_folded_uniform_32x64<false, false>);
        cfg_max_smem((const void*)kernel_folded_uniform_32x64<true, false>);
        cfg_max_smem((const void*)kernel_folded_uniform_32x64_cross_inplace);
        cfg_max_smem((const void*)kernel_folded_ragged_32x64<false, false>);
        cfg_max_smem((const void*)kernel_folded_ragged_32x64<true, false>);
        cfg_max_smem((const void*)kernel_folded_ragged_32x64_cross_inplace);
        cfg_max_smem((const void*)kernel_endpoint_32x64);
        cfg_max_smem((const void*)kernel_dense_tiled_32x64);
    });
}

} // namespace

FA2_API int fa2_init() {
    configure_attributes_once();
    return static_cast<int>(cudaGetLastError());
}

// mode: 0 = 64x64 branchless (Fine), 1 = 32x64 12w/SM (Coarse)
FA2_API int fa2_folded_uniform(
    const void* Q, const void* K, void* Out, void* Updated,
    const void* W_q, const void* W_merge, const void* ln_scale, const void* ln_bias, const void* W_cross,
    int streams, int num_wins, int win_len,
    int64_t bq, int64_t bk, int64_t bo,
    int64_t sq, int64_t sk,
    float eps, int cross, int paired, int mode, cudaStream_t stream
) {
    configure_attributes_once();
    int sq32 = static_cast<int>(sq), sk32 = static_cast<int>(sk);
    if (mode == 2 && !cross) {
        dim3 grid((win_len + 63) / 64, streams, num_wins);
        kernel_folded_uniform_64<false, false, true><<<grid, 128, 0, stream>>>(
            (const half*)Q, (const half*)K, (half*)Out, (half*)Updated,
            (const half*)W_q, (const half*)W_merge, (const half*)ln_scale, (const half*)ln_bias, (const half*)W_cross,
            streams, win_len, bq, bk, bo, sq32, sk32, eps
        );
        if (paired) {
            // Race-free single-pointer in-place cross pass (zero __restrict__ aliasing UB; L2-resident!)
            kernel_folded_uniform_64_cross_inplace<<<grid, 128, 0, stream>>>(
                (half*)Out, (const half*)K, streams, win_len, bo, bk, sk32
            );
        }
    } else if (mode == 1) {
        dim3 grid((win_len + 31) / 32, streams, num_wins);
        if (cross) {
            kernel_folded_uniform_32x64<true, false><<<grid, 128, 0, stream>>>(
                (const half*)Q, (const half*)K, (half*)Out, (half*)Updated,
                (const half*)W_q, (const half*)W_merge, (const half*)ln_scale, (const half*)ln_bias, (const half*)W_cross,
                streams, win_len, bq, bk, bo, sq32, sk32, eps
            );
        } else {
            kernel_folded_uniform_32x64<false, false><<<grid, 128, 0, stream>>>(
                (const half*)Q, (const half*)K, (half*)Out, (half*)Updated,
                (const half*)W_q, (const half*)W_merge, (const half*)ln_scale, (const half*)ln_bias, (const half*)W_cross,
                streams, win_len, bq, bk, bo, sq32, sk32, eps
            );
            if (paired) {
                // Race-free single-pointer in-place cross pass (zero __restrict__ aliasing UB; L2-resident!)
                kernel_folded_uniform_32x64_cross_inplace<<<grid, 128, 0, stream>>>(
                    (half*)Out, (const half*)K, streams, win_len, bo, bk, sk32
                );
            }
        }
    } else {
        dim3 grid((win_len + 63) / 64, streams, num_wins);
        if (cross) {
            kernel_folded_uniform_64<true, false><<<grid, 128, 0, stream>>>(
                (const half*)Q, (const half*)K, (half*)Out, (half*)Updated,
                (const half*)W_q, (const half*)W_merge, (const half*)ln_scale, (const half*)ln_bias, (const half*)W_cross,
                streams, win_len, bq, bk, bo, sq32, sk32, eps
            );
        } else if (paired) {
            kernel_folded_uniform_64<false, true><<<grid, 128, 0, stream>>>(
                (const half*)Q, (const half*)K, (half*)Out, (half*)Updated,
                (const half*)W_q, (const half*)W_merge, (const half*)ln_scale, (const half*)ln_bias, (const half*)W_cross,
                streams, win_len, bq, bk, bo, sq32, sk32, eps
            );
        } else {
            kernel_folded_uniform_64<false, false><<<grid, 128, 0, stream>>>(
                (const half*)Q, (const half*)K, (half*)Out, (half*)Updated,
                (const half*)W_q, (const half*)W_merge, (const half*)ln_scale, (const half*)ln_bias, (const half*)W_cross,
                streams, win_len, bq, bk, bo, sq32, sk32, eps
            );
        }
    }
    return static_cast<int>(cudaGetLastError());
}

FA2_API int fa2_folded_ragged(
    const void* Q, const void* K, void* Out, void* Updated, const void* Meta,
    const void* W_q, const void* W_merge, const void* ln_scale, const void* ln_bias, const void* W_cross,
    int streams, int num_tiles,
    int64_t bq, int64_t bk, int64_t bo,
    int64_t sq, int64_t sk,
    float eps, int cross, int paired, int mode, cudaStream_t stream
) {
    configure_attributes_once();
    int sq32 = static_cast<int>(sq), sk32 = static_cast<int>(sk);
    if (mode == 2 && !cross) {
        dim3 grid(streams, num_tiles, 1);
        kernel_folded_ragged_64<false, false, true><<<grid, 128, 0, stream>>>(
            (const half*)Q, (const half*)K, (half*)Out, (half*)Updated, (const int32_t*)Meta,
            (const half*)W_q, (const half*)W_merge, (const half*)ln_scale, (const half*)ln_bias, (const half*)W_cross,
            streams, num_tiles, bq, bk, bo, sq32, sk32, eps
        );
        if (paired) {
            // Race-free single-pointer in-place cross pass (zero __restrict__ aliasing UB; L2-resident!)
            kernel_folded_ragged_64_cross_inplace<<<grid, 128, 0, stream>>>(
                (half*)Out, (const half*)K, (const int32_t*)Meta, streams, num_tiles, bo, bk, sk32
            );
        }
    } else if (mode == 1) {
        // Splits each 64-row tile from subwin_tiles_64 into two 32-row halves with zero extra metadata
        dim3 grid(streams, num_tiles * 2, 1);
        if (cross) {
            kernel_folded_ragged_32x64<true, false><<<grid, 128, 0, stream>>>(
                (const half*)Q, (const half*)K, (half*)Out, (half*)Updated, (const int32_t*)Meta,
                (const half*)W_q, (const half*)W_merge, (const half*)ln_scale, (const half*)ln_bias, (const half*)W_cross,
                streams, num_tiles, bq, bk, bo, sq32, sk32, eps
            );
        } else {
            kernel_folded_ragged_32x64<false, false><<<grid, 128, 0, stream>>>(
                (const half*)Q, (const half*)K, (half*)Out, (half*)Updated, (const int32_t*)Meta,
                (const half*)W_q, (const half*)W_merge, (const half*)ln_scale, (const half*)ln_bias, (const half*)W_cross,
                streams, num_tiles, bq, bk, bo, sq32, sk32, eps
            );
            if (paired) {
                // Race-free single-pointer in-place cross pass (zero __restrict__ aliasing UB; L2-resident!)
                kernel_folded_ragged_32x64_cross_inplace<<<grid, 128, 0, stream>>>(
                    (half*)Out, (const half*)K, (const int32_t*)Meta, streams, num_tiles, bo, bk, sk32
                );
            }
        }
    } else {
        dim3 grid(streams, num_tiles, 1);
        if (cross) {
            kernel_folded_ragged_64<true, false><<<grid, 128, 0, stream>>>(
                (const half*)Q, (const half*)K, (half*)Out, (half*)Updated, (const int32_t*)Meta,
                (const half*)W_q, (const half*)W_merge, (const half*)ln_scale, (const half*)ln_bias, (const half*)W_cross,
                streams, num_tiles, bq, bk, bo, sq32, sk32, eps
            );
        } else if (paired) {
            kernel_folded_ragged_64<false, true><<<grid, 128, 0, stream>>>(
                (const half*)Q, (const half*)K, (half*)Out, (half*)Updated, (const int32_t*)Meta,
                (const half*)W_q, (const half*)W_merge, (const half*)ln_scale, (const half*)ln_bias, (const half*)W_cross,
                streams, num_tiles, bq, bk, bo, sq32, sk32, eps
            );
        } else {
            kernel_folded_ragged_64<false, false><<<grid, 128, 0, stream>>>(
                (const half*)Q, (const half*)K, (half*)Out, (half*)Updated, (const int32_t*)Meta,
                (const half*)W_q, (const half*)W_merge, (const half*)ln_scale, (const half*)ln_bias, (const half*)W_cross,
                streams, num_tiles, bq, bk, bo, sq32, sk32, eps
            );
        }
    }
    return static_cast<int>(cudaGetLastError());
}

FA2_API int fa2_endpoint_attention(
    const void* q0, const void* q1, const void* q2, const void* q3,
    const void* k0, const void* k1, const void* k2, const void* k3,
    const void* v0, const void* v1, const void* v2, const void* v3,
    void* Out, int streams, int num_wins, int win_len, int64_t bo,
    int same_kv, int mode, cudaStream_t stream
) {
    configure_attributes_once();
    if (same_kv && mode == 1) {
        dim3 grid((win_len + 31) / 32, streams, num_wins);
        kernel_endpoint_32x64<<<grid, 128, 0, stream>>>(
            (const half*)q0, (const half*)q1, (const half*)q2, (const half*)q3,
            (const half*)k0, (const half*)k1, (const half*)k2, (const half*)k3,
            (half*)Out, streams, win_len, bo
        );
    } else if (same_kv) {
        dim3 grid((win_len + 63) / 64, streams, num_wins);
        kernel_endpoint_64<true><<<grid, 128, 0, stream>>>(
            (const half*)q0, (const half*)q1, (const half*)q2, (const half*)q3,
            (const half*)k0, (const half*)k1, (const half*)k2, (const half*)k3,
            (const half*)v0, (const half*)v1, (const half*)v2, (const half*)v3,
            (half*)Out, streams, win_len, bo
        );
    } else {
        dim3 grid((win_len + 63) / 64, streams, num_wins);
        kernel_endpoint_64<false><<<grid, 128, 0, stream>>>(
            (const half*)q0, (const half*)q1, (const half*)q2, (const half*)q3,
            (const half*)k0, (const half*)k1, (const half*)k2, (const half*)k3,
            (const half*)v0, (const half*)v1, (const half*)v2, (const half*)v3,
            (half*)Out, streams, win_len, bo
        );
    }
    return static_cast<int>(cudaGetLastError());
}

FA2_API int fa2_dense_tiled(
    const void* Q, const void* K, const void* V, void* Out,
    int streams, int num_wins, int win_len,
    int64_t bq, int64_t bk, int64_t bv, int64_t bo,
    int64_t sq, int64_t sk, int64_t sv,
    int swap, int same_kv, int mode, cudaStream_t stream
) {
    configure_attributes_once();
    int sq32 = static_cast<int>(sq), sk32 = static_cast<int>(sk), sv32 = static_cast<int>(sv);
    if (same_kv && mode == 1) {
        dim3 grid((win_len + 31) / 32, streams, num_wins);
        kernel_dense_tiled_32x64<<<grid, 128, 0, stream>>>(
            (const half*)Q, (const half*)K, (half*)Out,
            streams, win_len, bq, bk, bo, sq32, sk32, swap
        );
    } else if (same_kv) {
        dim3 grid((win_len + 63) / 64, streams, num_wins);
        kernel_dense_tiled_64<true><<<grid, 128, 0, stream>>>(
            (const half*)Q, (const half*)K, (const half*)V, (half*)Out,
            streams, win_len, bq, bk, bv, bo, sq32, sk32, sv32, swap
        );
    } else {
        dim3 grid((win_len + 63) / 64, streams, num_wins);
        kernel_dense_tiled_64<false><<<grid, 128, 0, stream>>>(
            (const half*)Q, (const half*)K, (const half*)V, (half*)Out,
            streams, win_len, bq, bk, bv, bo, sq32, sk32, sv32, swap
        );
    }
    return static_cast<int>(cudaGetLastError());
}
