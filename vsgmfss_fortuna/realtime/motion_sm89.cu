// Custom SM89 CUDA Motion Engine for GMFSS Base Phase C (Track 2, V2).
//
// Strict Track A invariants across EVERY kernel:
//   - 0 B stack/local spill, 0 LDL, 0 STL
//   - 0 HMMA.16816.F16 (100% HMMA.16816.F32 / FP32 accumulators)
//   - 0 QMMA (no FP8), 0 sm75_xmma, 0 hot-loop CALL
//   - Zero TensorRT, Zero Triton/Gluon in steady-state GMFlow Motion
//
// V2 upgrades:
//   - Fixed 2-stage double-buffer end-of-loop __syncthreads() in M2/M3/M4
//   - Software-pipelined b_reg[2][4] ldmatrix_x4 across all GEMM loops
//   - M1 FFN: interleaved GELU (MUFU.TANH) inside MLP2 k-loop (hides 75% of SFU latency),
//     L1-cached cp.async.ca for shared weights across 2 CTAs/SM, and BM48 (WARPS=3, 2 CTAs/SM,
//     340 CTAs = 2.833 waves = 94.4% wave efficiency on Coarse L=8160!)
//   - M2 Global Corr: branchless <FULL_TILE> specialization + cp.async.ca
//   - M3 Global Prop: branchless peeled first/middle/tail loop + cp.async.ca

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <mutex>

#ifdef _WIN32
#define MOTION_API extern "C" __declspec(dllexport)
#else
#define MOTION_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr float SCALE_LOG2 = 0.12751743082459868f;
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float neg_inf() {
    return __int_as_float(0xff800000);
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_pred(uint32_t smem_addr, const void* gmem_ptr, bool valid) {
    int src_size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_ca_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_ca_16_pred(uint32_t smem_addr, const void* gmem_ptr, bool valid) {
    int src_size = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size) : "memory");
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

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ uint4 ldg_nc_u4(const uint4* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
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

__device__ __forceinline__ float tanh_approx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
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

__device__ __forceinline__ float gelu_f32(float h) {
    float s = fminf(h * h, 25.0f);
    float p = __fmaf_rn(s, -0.0000083791157854673334f, -0.00025861728368548861f);
    p = __fmaf_rn(s, p, 0.036744133862345714f);
    p = __fmaf_rn(s, p, 0.7976781825246404f);
    float th = tanh_approx(h * p);
    return 0.5f * h * (1.0f + th);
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

struct FastDiv {
    uint32_t d;
    uint32_t mul;
    uint32_t shift;
};

static inline FastDiv make_fast_div(uint32_t d) {
    FastDiv fd;
    fd.d = d;
    if (d <= 1u) {
        fd.mul = 0u;
        fd.shift = 0u;
        return fd;
    }
    uint32_t l = 0u;
    while ((1u << l) < d) ++l;
    uint64_t pow2 = 1ULL << (32u + l);
    uint64_t m = (pow2 + d - 1u) / d;
    if (m >= (1ULL << 32)) {
        uint64_t pow2_31 = 1ULL << (31u + l);
        uint64_t m31 = (pow2_31 + d - 1u) / d;
        fd.mul = static_cast<uint32_t>(m31);
        fd.shift = l - 1u;
        return fd;
    }
    fd.mul = static_cast<uint32_t>(m);
    fd.shift = l;
    return fd;
}

__device__ __forceinline__ uint32_t fast_div_u32(uint32_t n, FastDiv fd) {
    if (fd.d <= 1u) return n;
    uint32_t q = __umulhi(n, fd.mul) >> fd.shift;
    uint32_t r = n - q * fd.d;
    if (r >= fd.d) ++q;
    return q;
}

// ============================================================================
// Common Swizzled SMEM Helpers
// ============================================================================
template <int THREADS, bool CACHE_L1 = true>
__device__ __forceinline__ void cp_load_mat64x128(
    uint32_t smem_base, const half* __restrict__ g_ptr, int tid
) {
    if constexpr (THREADS == 128 || THREADS == 256) {
        constexpr int R_STEP = THREADS >> 4;
        constexpr int ITERS = 64 / R_STEP;
        int r_sub = tid >> 4;
        int c = tid & 15;
        int c_swz = c ^ (r_sub & 7);
        uint32_t s_addr = smem_base + static_cast<uint32_t>((r_sub * 16 + c_swz) * 16);
        const half* gp = g_ptr + r_sub * 128 + c * 8;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            if constexpr (CACHE_L1) cp_async_ca_16(s_addr + static_cast<uint32_t>(it * R_STEP * 256), gp + it * R_STEP * 128);
            else cp_async_cg_16(s_addr + static_cast<uint32_t>(it * R_STEP * 256), gp + it * R_STEP * 128);
        }
    } else {
        // 96 threads (3 warps) or 192 threads (6 warps)
#pragma unroll
        for (int idx = tid; idx < 1024; idx += THREADS) {
            int r = idx >> 4;
            int c = idx & 15;
            int c_swz = c ^ (r & 7);
            if constexpr (CACHE_L1) cp_async_ca_16(smem_base + static_cast<uint32_t>((r * 16 + c_swz) * 16), g_ptr + r * 128 + c * 8);
            else cp_async_cg_16(smem_base + static_cast<uint32_t>((r * 16 + c_swz) * 16), g_ptr + r * 128 + c * 8);
        }
    }
}

template <int THREADS, int ROWS, bool CACHE_L1 = false>
__device__ __forceinline__ void cp_load_rows_128_pred(
    uint32_t smem_base, const half* __restrict__ g_ptr, int valid_rows,
    const half* __restrict__ safe_ptr, int tid
) {
    if constexpr ((THREADS == 128 || THREADS == 256) && (ROWS % (THREADS >> 4) == 0)) {
        constexpr int R_STEP = THREADS >> 4;
        constexpr int ITERS = ROWS / R_STEP;
        int r_sub = tid >> 4;
        int c = tid & 15;
        int c_swz = c ^ (r_sub & 7);
        uint32_t s_addr = smem_base + static_cast<uint32_t>((r_sub * 16 + c_swz) * 16);
        const half* gp = g_ptr + r_sub * 128 + c * 8;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int r = it * R_STEP + r_sub;
            bool v = r < valid_rows;
            if constexpr (CACHE_L1) {
                cp_async_ca_16_pred(s_addr + static_cast<uint32_t>(it * R_STEP * 256), v ? (gp + it * R_STEP * 128) : safe_ptr, v);
            } else {
                cp_async_cg_16_pred(s_addr + static_cast<uint32_t>(it * R_STEP * 256), v ? (gp + it * R_STEP * 128) : safe_ptr, v);
            }
        }
    } else {
        constexpr int TOTAL = ROWS * 16;
#pragma unroll
        for (int idx = tid; idx < TOTAL; idx += THREADS) {
            int r = idx >> 4;
            int c = idx & 15;
            int c_swz = c ^ (r & 7);
            bool v = r < valid_rows;
            if constexpr (CACHE_L1) {
                cp_async_ca_16_pred(smem_base + static_cast<uint32_t>((r * 16 + c_swz) * 16), v ? (g_ptr + r * 128 + c * 8) : safe_ptr, v);
            } else {
                cp_async_cg_16_pred(smem_base + static_cast<uint32_t>((r * 16 + c_swz) * 16), v ? (g_ptr + r * 128 + c * 8) : safe_ptr, v);
            }
        }
    }
}

template <int THREADS, bool CACHE_L1 = true>
__device__ __forceinline__ void cp_load_mat128x64(
    uint32_t smem_base, const half* __restrict__ g_ptr, int tid
) {
    if constexpr (THREADS == 128 || THREADS == 256) {
        constexpr int R_STEP = THREADS >> 3;
        constexpr int ITERS = 128 / R_STEP;
        int r_sub = tid >> 3;
        int c = tid & 7;
        int c_swz = c ^ (r_sub & 7);
        uint32_t s_addr = smem_base + static_cast<uint32_t>((r_sub * 8 + c_swz) * 16);
        const half* gp = g_ptr + r_sub * 64 + c * 8;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            if constexpr (CACHE_L1) cp_async_ca_16(s_addr + static_cast<uint32_t>(it * R_STEP * 128), gp + it * R_STEP * 64);
            else cp_async_cg_16(s_addr + static_cast<uint32_t>(it * R_STEP * 128), gp + it * R_STEP * 64);
        }
    } else {
#pragma unroll
        for (int idx = tid; idx < 1024; idx += THREADS) {
            int r = idx >> 3;
            int c = idx & 7;
            int c_swz = c ^ (r & 7);
            if constexpr (CACHE_L1) cp_async_ca_16(smem_base + static_cast<uint32_t>((r * 8 + c_swz) * 16), g_ptr + r * 64 + c * 8);
            else cp_async_cg_16(smem_base + static_cast<uint32_t>((r * 8 + c_swz) * 16), g_ptr + r * 64 + c * 8);
        }
    }
}

__device__ __forceinline__ void load_a_from_smem_128(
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

// Software-pipelined B-operand ldmatrix_x4 GEMM: [16, 128] @ [8*N_TILES, 128]^T
template <int N_TILES, bool ZERO_INIT>
__device__ __forceinline__ void gemm_16xN_k128_areg(
    float out[N_TILES][4], const uint32_t a_reg[8][4], uint32_t w_smem_base, int lane
) {
    if constexpr (ZERO_INIT) {
#pragma unroll
        for (int n = 0; n < N_TILES; ++n) {
            out[n][0] = 0.0f; out[n][1] = 0.0f; out[n][2] = 0.0f; out[n][3] = 0.0f;
        }
    }
    constexpr int N2_MAX = N_TILES / 2;
    uint32_t lane_n = static_cast<uint32_t>(((lane >> 4) << 3) | (lane & 7));
    uint32_t lane_c0 = static_cast<uint32_t>(((lane >> 3) & 1) ^ (lane & 7));
    uint32_t w_n_base = w_smem_base + lane_n * 256u;
    asm volatile("" : "+r"(w_n_base), "+r"(lane_c0));

    uint32_t b_cur[4], b_nxt[4];
    uint32_t base_k0 = w_n_base + lane_c0 * 16u;
    ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], base_k0);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t base_k = w_n_base + (static_cast<uint32_t>(2 * k) ^ lane_c0) * 16u;
        uint32_t base_kn = (k < 7) ? (w_n_base + (static_cast<uint32_t>(2 * (k + 1)) ^ lane_c0) * 16u) : base_k;
#pragma unroll
        for (int n2 = 0; n2 < N2_MAX; ++n2) {
            if (n2 + 1 < N2_MAX) {
                ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], base_k + static_cast<uint32_t>((n2 + 1) * 16 * 256));
            } else if (k + 1 < 8) {
                ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], base_kn);
            }
            mma_m16n8k16_f32(
                out[2 * n2][0], out[2 * n2][1], out[2 * n2][2], out[2 * n2][3],
                a_reg[k][0], a_reg[k][1], a_reg[k][2], a_reg[k][3], b_cur[0], b_cur[1]
            );
            mma_m16n8k16_f32(
                out[2 * n2 + 1][0], out[2 * n2 + 1][1], out[2 * n2 + 1][2], out[2 * n2 + 1][3],
                a_reg[k][0], a_reg[k][1], a_reg[k][2], a_reg[k][3], b_cur[2], b_cur[3]
            );
            b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
    }
}

// Fused GELU-interleaved MLP2 GEMM: computes GELU(h_reg[2*k..2*k+1]) overlapped with MMA of k-1!
// Pre-computed act0 (k=0 GELU) allows hiding k=0 GELU before cp_async_wait!
__device__ __forceinline__ void gemm_16x128_k64_gelu_pre0(
    float acc[16][4], const float h_reg[8][4], const uint32_t act0[4], uint32_t w_dn_smem, int lane
) {
    uint32_t lane_n = static_cast<uint32_t>(((lane >> 4) << 3) | (lane & 7));
    uint32_t lane_c0 = static_cast<uint32_t>(((lane >> 3) & 1) ^ (lane & 7));
    uint32_t w_n_base = w_dn_smem + lane_n * 128u;
    asm volatile("" : "+r"(w_n_base), "+r"(lane_c0));

    uint32_t act_cur[4] = {act0[0], act0[1], act0[2], act0[3]};
    uint32_t b_cur[4], b_nxt[4];
    ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], w_n_base + lane_c0 * 16u);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t base_k = w_n_base + (static_cast<uint32_t>(2 * k) ^ lane_c0) * 16u;
        uint32_t base_kn = (k < 3) ? (w_n_base + (static_cast<uint32_t>(2 * (k + 1)) ^ lane_c0) * 16u) : base_k;
        uint32_t act_nxt[4];

#pragma unroll
        for (int n2 = 0; n2 < 8; ++n2) {
            if (n2 + 1 < 8) {
                ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], base_k + static_cast<uint32_t>((n2 + 1) * 16 * 128));
            } else if (k + 1 < 4) {
                ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], base_kn);
            }
            mma_m16n8k16_f32(
                acc[2 * n2][0], acc[2 * n2][1], acc[2 * n2][2], acc[2 * n2][3],
                act_cur[0], act_cur[1], act_cur[2], act_cur[3], b_cur[0], b_cur[1]
            );
            if (k + 1 < 4) {
                if (n2 == 0) act_nxt[0] = pack_half2(gelu_f32(h_reg[2 * k + 2][0]), gelu_f32(h_reg[2 * k + 2][1]));
                else if (n2 == 2) act_nxt[1] = pack_half2(gelu_f32(h_reg[2 * k + 2][2]), gelu_f32(h_reg[2 * k + 2][3]));
                else if (n2 == 4) act_nxt[2] = pack_half2(gelu_f32(h_reg[2 * k + 3][0]), gelu_f32(h_reg[2 * k + 3][1]));
                else if (n2 == 6) act_nxt[3] = pack_half2(gelu_f32(h_reg[2 * k + 3][2]), gelu_f32(h_reg[2 * k + 3][3]));
            }
            mma_m16n8k16_f32(
                acc[2 * n2 + 1][0], acc[2 * n2 + 1][1], acc[2 * n2 + 1][2], acc[2 * n2 + 1][3],
                act_cur[0], act_cur[1], act_cur[2], act_cur[3], b_cur[2], b_cur[3]
            );
            b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
        if (k + 1 < 4) {
            act_cur[0] = act_nxt[0]; act_cur[1] = act_nxt[1];
            act_cur[2] = act_nxt[2]; act_cur[3] = act_nxt[3];
        }
    }
}

__device__ __forceinline__ void gemm_16x24_k128_areg(
    float out[3][4], const uint32_t a_reg[8][4], uint32_t k_row_smem, int lane
) {
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        out[n][0] = 0.0f; out[n][1] = 0.0f; out[n][2] = 0.0f; out[n][3] = 0.0f;
    }
    uint32_t lane_n = static_cast<uint32_t>(((lane >> 4) << 3) | (lane & 7));
    uint32_t lane_n2 = static_cast<uint32_t>(16 + (lane & 7));
    uint32_t lane_c0 = static_cast<uint32_t>(((lane >> 3) & 1) ^ (lane & 7));
    asm volatile("" : "+r"(k_row_smem), "+r"(lane_c0));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t c_swz_off = (static_cast<uint32_t>(2 * k) ^ lane_c0) * 16u;
        uint32_t b0, b1, b2, b3, c0, c1;
        ldmatrix_x4(b0, b1, b2, b3, k_row_smem + lane_n * 256u + c_swz_off);
        ldmatrix_x2(c0, c1, k_row_smem + lane_n2 * 256u + c_swz_off);
        mma_m16n8k16_f32(out[0][0], out[0][1], out[0][2], out[0][3], a_reg[k][0], a_reg[k][1], a_reg[k][2], a_reg[k][3], b0, b1);
        mma_m16n8k16_f32(out[1][0], out[1][1], out[1][2], out[1][3], a_reg[k][0], a_reg[k][1], a_reg[k][2], a_reg[k][3], b2, b3);
        mma_m16n8k16_f32(out[2][0], out[2][1], out[2][2], out[2][3], a_reg[k][0], a_reg[k][1], a_reg[k][2], a_reg[k][3], c0, c1);
    }
}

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
// M1: Zero-Spill SM89 Fused FFN V3 (cp_async_cg, BM64 2CTA/SM & BM128 1CTA/SM, BN64 & BN128)
// ============================================================================
template <int WARPS, bool ENDPOINTS, bool INTERLEAVE_GELU>
__global__ void __launch_bounds__(WARPS * 32, (WARPS <= 4) ? 2 : 1)
kernel_fused_ffn(
    const half* __restrict__ X0,
    const half* __restrict__ X1,
    const half* __restrict__ X2,
    const half* __restrict__ X3,
    const half* __restrict__ A,
    const half* __restrict__ W_merge,
    const half* __restrict__ W_ffn_pack,
    const half* __restrict__ N1,
    const half* __restrict__ B1,
    const half* __restrict__ N2,
    const half* __restrict__ B2,
    const int32_t* __restrict__ Order,
    half* __restrict__ Y,
    int length,
    float eps1,
    float eps2
) {
    constexpr int THREADS = WARPS * 32;
    constexpr int BM = WARPS * 16;
    __shared__ alignas(128) half smem[3][8192]; // 48 KB

    int row0 = blockIdx.x * BM;
    int stream = blockIdx.y;
    int valid_rows = min(BM, length - row0);
    if (valid_rows <= 0) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    uint32_t buf0 = smem_u32(smem[0]);
    uint32_t buf1 = smem_u32(smem[1]);
    uint32_t buf2 = smem_u32(smem[2]);

    const half* a_stream = A + static_cast<int64_t>(stream) * length * 128;
    const half* x_stream = ENDPOINTS ? pick4(stream, X0, X1, X2, X3)
                                     : (X0 + static_cast<int64_t>(stream) * length * 128);

    // Stage 0a: Load A[row0 .. row0+BM) into smem[0..1] + W_merge[0:64] into smem[2]
    cp_load_rows_128_pred<THREADS, BM, false>(buf0, a_stream + static_cast<int64_t>(row0) * 128, valid_rows, a_stream, tid);
    cp_load_mat64x128<THREADS, false>(buf2, W_merge, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t x_reg[8][4];
    load_a_from_smem_128(x_reg, buf0, warp_id, lane);
    __syncthreads();

    // Stage 0b: Load W_merge[64:128] -> smem[0] and X[0:min(BM,64)] -> smem[1]; compute merged[0..7]
    cp_load_mat64x128<THREADS, false>(buf0, W_merge + 64 * 128, tid);
    cp_load_rows_128_pred<THREADS, (BM < 64 ? BM : 64), false>(
        buf1, x_stream + static_cast<int64_t>(row0) * 128, min(valid_rows, 64), x_stream, tid
    );
    cp_async_commit();

    float acc[16][4];
    gemm_16xN_k128_areg<8, true>(acc, x_reg, buf2, lane);
    cp_async_wait<0>();
    __syncthreads();

    // Stage 0c: If BM > 64, load X[64:BM] -> smem[2]; compute merged[8..15]
    if constexpr (BM > 64) {
        cp_load_rows_128_pred<THREADS, BM - 64, false>(
            buf2, x_stream + static_cast<int64_t>(row0 + 64) * 128, max(0, valid_rows - 64), x_stream, tid
        );
        cp_async_commit();
    }
    gemm_16xN_k128_areg<8, true>(acc + 8, x_reg, buf0, lane);
    if constexpr (BM > 64) {
        cp_async_wait<0>();
    }
    __syncthreads();

    load_a_from_smem_128(x_reg, buf1, warp_id, lane);
    __syncthreads();

    // Stage 0e: Prefetch W_up_src[0] -> buf0, W_up_msg[0] -> buf1 (cp.async.cg!) while running LN1
    cp_load_mat64x128<THREADS, false>(buf0, W_ffn_pack, tid);
    cp_async_commit();
    cp_load_mat64x128<THREADS, false>(buf1, W_ffn_pack + 8192, tid);
    cp_async_commit();

    float inv_std0, inv_std1;
    quad_layernorm_stats(acc, eps1, inv_std0, inv_std1);

    uint32_t msg_reg[8][4];
    const __half2* n1_2 = reinterpret_cast<const __half2*>(N1);
    const __half2* b1_2 = reinterpret_cast<const __half2*>(B1);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c0 = 2 * k, c1 = 2 * k + 1;
        float2 s0 = __half22float2(n1_2[c0 * 4 + t]);
        float2 o0 = __half22float2(b1_2[c0 * 4 + t]);
        float2 s1 = __half22float2(n1_2[c1 * 4 + t]);
        float2 o1 = __half22float2(b1_2[c1 * 4 + t]);
        msg_reg[k][0] = pack_half2(__fmaf_rn(acc[c0][0] * inv_std0, s0.x, o0.x), __fmaf_rn(acc[c0][1] * inv_std0, s0.y, o0.y));
        msg_reg[k][1] = pack_half2(__fmaf_rn(acc[c0][2] * inv_std1, s0.x, o0.x), __fmaf_rn(acc[c0][3] * inv_std1, s0.y, o0.y));
        msg_reg[k][2] = pack_half2(__fmaf_rn(acc[c1][0] * inv_std0, s1.x, o1.x), __fmaf_rn(acc[c1][1] * inv_std0, s1.y, o1.y));
        msg_reg[k][3] = pack_half2(__fmaf_rn(acc[c1][2] * inv_std1, s1.x, o1.x), __fmaf_rn(acc[c1][3] * inv_std1, s1.y, o1.y));
    }

#pragma unroll
    for (int c = 0; c < 16; ++c) {
        acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
    }

    cp_async_wait<1>();
    __syncthreads();

    // Stage 1: 16-tile pipelined MLP0 + GELU + MLP2
    const half* w_ptr = W_ffn_pack;
    for (int tile = 0; tile < 16; ++tile) {
        // Step 1: Prefetch W_dn[tile] -> buf2; compute h = x @ W_up_src[tile]^T from buf0
        cp_load_mat128x64<THREADS, false>(buf2, w_ptr + 2 * 8192, tid);
        cp_async_commit();

        float h_reg[8][4];
        gemm_16xN_k128_areg<8, true>(h_reg, x_reg, buf0, lane);

        cp_async_wait<1>();
        __syncthreads();

        // Step 2: Prefetch W_up_src[tile+1] -> buf0; compute h += msg @ W_up_msg[tile]^T from buf1
        if (tile < 15) {
            cp_load_mat64x128<THREADS, false>(buf0, w_ptr + 3 * 8192, tid);
            cp_async_commit();
        }

        gemm_16xN_k128_areg<8, false>(h_reg, msg_reg, buf1, lane);

        // Overlap k=0 GELU BEFORE waiting on W_dn[tile]!
        uint32_t act0[4];
        act0[0] = pack_half2(gelu_f32(h_reg[0][0]), gelu_f32(h_reg[0][1]));
        act0[1] = pack_half2(gelu_f32(h_reg[0][2]), gelu_f32(h_reg[0][3]));
        act0[2] = pack_half2(gelu_f32(h_reg[1][0]), gelu_f32(h_reg[1][1]));
        act0[3] = pack_half2(gelu_f32(h_reg[1][2]), gelu_f32(h_reg[1][3]));

        if (tile < 15) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (tile < 15) {
            cp_load_mat64x128<THREADS, false>(buf1, w_ptr + 4 * 8192, tid);
            cp_async_commit();
        }

        gemm_16x128_k64_gelu_pre0(acc, h_reg, act0, buf2, lane);

        if (tile < 15) cp_async_wait<1>();
        __syncthreads();

        w_ptr += 3 * 8192;
    }

    // Stage 2: LN2(acc) + Residual(x_reg) -> SMEM[0..1] -> Coalesced Order scatter
    quad_layernorm_stats(acc, eps2, inv_std0, inv_std1);

    int32_t* dest_smem = reinterpret_cast<int32_t*>(smem[2]);
    for (int idx = tid; idx < valid_rows; idx += THREADS) {
        dest_smem[idx] = Order[row0 + idx];
    }

    uint32_t* out_s = reinterpret_cast<uint32_t*>(smem[0]);
    const __half2* n2_2 = reinterpret_cast<const __half2*>(N2);
    const __half2* b2_2 = reinterpret_cast<const __half2*>(B2);
    int r0 = warp_id * 16 + g;
    int r1 = r0 + 8;

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c0 = 2 * k, c1 = 2 * k + 1;
        float2 s0 = __half22float2(n2_2[c0 * 4 + t]);
        float2 o0 = __half22float2(b2_2[c0 * 4 + t]);
        float2 s1 = __half22float2(n2_2[c1 * 4 + t]);
        float2 o1 = __half22float2(b2_2[c1 * 4 + t]);
        __half2 xr0 = *reinterpret_cast<const __half2*>(&x_reg[k][0]);
        __half2 xr1 = *reinterpret_cast<const __half2*>(&x_reg[k][1]);
        __half2 xr2 = *reinterpret_cast<const __half2*>(&x_reg[k][2]);
        __half2 xr3 = *reinterpret_cast<const __half2*>(&x_reg[k][3]);
        __half2 n0 = __floats2half2_rn(__fmaf_rn(acc[c0][0] * inv_std0, s0.x, o0.x), __fmaf_rn(acc[c0][1] * inv_std0, s0.y, o0.y));
        __half2 n1 = __floats2half2_rn(__fmaf_rn(acc[c0][2] * inv_std1, s0.x, o0.x), __fmaf_rn(acc[c0][3] * inv_std1, s0.y, o0.y));
        __half2 n2 = __floats2half2_rn(__fmaf_rn(acc[c1][0] * inv_std0, s1.x, o1.x), __fmaf_rn(acc[c1][1] * inv_std0, s1.y, o1.y));
        __half2 n3 = __floats2half2_rn(__fmaf_rn(acc[c1][2] * inv_std1, s1.x, o1.x), __fmaf_rn(acc[c1][3] * inv_std1, s1.y, o1.y));
        __half2 y0 = __hadd2(n0, xr0);
        __half2 y1 = __hadd2(n1, xr1);
        __half2 y2 = __hadd2(n2, xr2);
        __half2 y3 = __hadd2(n3, xr3);
        out_s[(r0 * 16 + (c0 ^ g)) * 4 + t] = *reinterpret_cast<const uint32_t*>(&y0);
        out_s[(r1 * 16 + (c0 ^ g)) * 4 + t] = *reinterpret_cast<const uint32_t*>(&y1);
        out_s[(r0 * 16 + (c1 ^ g)) * 4 + t] = *reinterpret_cast<const uint32_t*>(&y2);
        out_s[(r1 * 16 + (c1 ^ g)) * 4 + t] = *reinterpret_cast<const uint32_t*>(&y3);
    }
    __syncthreads();

    uint4* y_base = reinterpret_cast<uint4*>(Y + static_cast<int64_t>(stream) * length * 128);
    const uint4* s_u4 = reinterpret_cast<const uint4*>(smem[0]);
    int r_sub = tid >> 4;
    int c = tid & 15;
    constexpr int ROW_STEP = THREADS >> 4;
#pragma unroll
    for (int r = r_sub; r < BM; r += ROW_STEP) {
        if (r < valid_rows) {
            int dst_row = dest_smem[r];
            y_base[static_cast<int64_t>(dst_row) * 16 + c] = s_u4[r * 16 + (c ^ (r & 7))];
        }
    }
}

// ============================================================================
// M1 V4/V5: Zero-Barrier Direct-LDG.E.128.CONSTANT Fused FFN (4-deep MLP prefetch!)
// ============================================================================
template <int K_STEPS, int N_PAIRS, int PREF, bool ZERO_INIT>
__device__ __forceinline__ void gemm_16xN_ldg(
    float out[N_PAIRS * 2][4], const uint32_t a_reg[K_STEPS][4], const uint4* __restrict__ w_lane
) {
    if constexpr (ZERO_INIT) {
#pragma unroll
        for (int n = 0; n < N_PAIRS * 2; ++n) {
            out[n][0] = 0.0f; out[n][1] = 0.0f; out[n][2] = 0.0f; out[n][3] = 0.0f;
        }
    }
    constexpr int TOTAL = K_STEPS * N_PAIRS;
    uint4 buf[PREF];
#pragma unroll
    for (int p = 0; p < PREF; ++p) {
        if (p < TOTAL) buf[p] = ldg_nc_u4(w_lane + p * 32);
    }
#pragma unroll
    for (int idx = 0; idx < TOTAL; ++idx) {
        int kk = idx / N_PAIRS;
        int n2 = idx - kk * N_PAIRS;
        uint4 b_cur = buf[idx % PREF];
        if (idx + PREF < TOTAL) buf[idx % PREF] = ldg_nc_u4(w_lane + (idx + PREF) * 32);
        mma_m16n8k16_f32(
            out[2 * n2][0], out[2 * n2][1], out[2 * n2][2], out[2 * n2][3],
            a_reg[kk][0], a_reg[kk][1], a_reg[kk][2], a_reg[kk][3], b_cur.x, b_cur.y
        );
        mma_m16n8k16_f32(
            out[2 * n2 + 1][0], out[2 * n2 + 1][1], out[2 * n2 + 1][2], out[2 * n2 + 1][3],
            a_reg[kk][0], a_reg[kk][1], a_reg[kk][2], a_reg[kk][3], b_cur.z, b_cur.w
        );
    }
}

template <int BN_TILES, int PREF>
__device__ __forceinline__ void gemm_16x128_kBN_gelu_ldg(
    float acc[16][4], const float h_reg[BN_TILES][4], const uint4* __restrict__ w_lane
) {
    constexpr int K_STEPS = BN_TILES / 2;
    constexpr int TOTAL = K_STEPS * 8;
    uint32_t act_cur[4];
    act_cur[0] = pack_half2(gelu_f32(h_reg[0][0]), gelu_f32(h_reg[0][1]));
    act_cur[1] = pack_half2(gelu_f32(h_reg[0][2]), gelu_f32(h_reg[0][3]));
    act_cur[2] = pack_half2(gelu_f32(h_reg[1][0]), gelu_f32(h_reg[1][1]));
    act_cur[3] = pack_half2(gelu_f32(h_reg[1][2]), gelu_f32(h_reg[1][3]));

    uint4 buf[PREF];
#pragma unroll
    for (int p = 0; p < PREF; ++p) {
        if (p < TOTAL) buf[p] = ldg_nc_u4(w_lane + p * 32);
    }
#pragma unroll
    for (int k = 0; k < K_STEPS; ++k) {
        uint32_t act_nxt[4];
#pragma unroll
        for (int n2 = 0; n2 < 8; ++n2) {
            int idx = k * 8 + n2;
            uint4 b_cur = buf[idx % PREF];
            if (idx + PREF < TOTAL) buf[idx % PREF] = ldg_nc_u4(w_lane + (idx + PREF) * 32);
            mma_m16n8k16_f32(
                acc[2 * n2][0], acc[2 * n2][1], acc[2 * n2][2], acc[2 * n2][3],
                act_cur[0], act_cur[1], act_cur[2], act_cur[3], b_cur.x, b_cur.y
            );
            if (k + 1 < K_STEPS) {
                if (n2 == 0) act_nxt[0] = pack_half2(gelu_f32(h_reg[2 * k + 2][0]), gelu_f32(h_reg[2 * k + 2][1]));
                else if (n2 == 2) act_nxt[1] = pack_half2(gelu_f32(h_reg[2 * k + 2][2]), gelu_f32(h_reg[2 * k + 2][3]));
                else if (n2 == 4) act_nxt[2] = pack_half2(gelu_f32(h_reg[2 * k + 3][0]), gelu_f32(h_reg[2 * k + 3][1]));
                else if (n2 == 6) act_nxt[3] = pack_half2(gelu_f32(h_reg[2 * k + 3][2]), gelu_f32(h_reg[2 * k + 3][3]));
            }
            mma_m16n8k16_f32(
                acc[2 * n2 + 1][0], acc[2 * n2 + 1][1], acc[2 * n2 + 1][2], acc[2 * n2 + 1][3],
                act_cur[0], act_cur[1], act_cur[2], act_cur[3], b_cur.z, b_cur.w
            );
        }
        if (k + 1 < K_STEPS) {
            act_cur[0] = act_nxt[0]; act_cur[1] = act_nxt[1];
            act_cur[2] = act_nxt[2]; act_cur[3] = act_nxt[3];
        }
    }
}

template <int WARPS, int BN, int MIN_CTAS, bool ENDPOINTS>
__global__ void __launch_bounds__(WARPS * 32, MIN_CTAS)
kernel_fused_ffn_ldg(
    const half* __restrict__ X0,
    const half* __restrict__ X1,
    const half* __restrict__ X2,
    const half* __restrict__ X3,
    const half* __restrict__ A,
    const uint4* __restrict__ W_ldg_all, // [W_merge (2048 u4), TILES x (W_up_src, W_up_msg, W_dn)]
    const half* __restrict__ N1,
    const half* __restrict__ B1,
    const half* __restrict__ N2,
    const half* __restrict__ B2,
    const int32_t* __restrict__ Order,
    half* __restrict__ Y,
    int length,
    float eps1,
    float eps2
) {
    constexpr int THREADS = WARPS * 32;
    constexpr int BM = WARPS * 16;
    constexpr int TILES = 1024 / BN;
    constexpr int BN_TILES = BN / 8;
    constexpr int BN_PAIRS = BN / 16;
    constexpr int UP_U4 = 8 * BN_PAIRS * 32;   // 128 x BN in uint4
    constexpr int DN_U4 = BN_PAIRS * 8 * 32;   // BN x 128 in uint4
    // ONLY 16 KB (BM=64) or 32 KB (BM=128) SMEM -> 96 KB L1 cache shares W across all warps!
    __shared__ alignas(128) half smem_io[BM * 128];
    __shared__ alignas(16) int32_t dest_smem[BM];

    int row0 = blockIdx.x * BM;
    int stream = blockIdx.y;
    int valid_rows = min(BM, length - row0);
    if (valid_rows <= 0) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    uint32_t sio = smem_u32(smem_io);
    const half* a_stream = A + static_cast<int64_t>(stream) * length * 128;
    const half* x_stream = ENDPOINTS ? pick4(stream, X0, X1, X2, X3)
                                     : (X0 + static_cast<int64_t>(stream) * length * 128);

    // Stage 0a: Load A -> smem_io -> x_reg (temporary)
    cp_load_rows_128_pred<THREADS, BM, false>(sio, a_stream + static_cast<int64_t>(row0) * 128, valid_rows, a_stream, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t x_reg[8][4];
    load_a_from_smem_128(x_reg, sio, warp_id, lane);
    __syncthreads();

    // Stage 0b: Overlap X DRAM load with W_merge GEMM via LDG.E.128.CONSTANT!
    cp_load_rows_128_pred<THREADS, BM, false>(sio, x_stream + static_cast<int64_t>(row0) * 128, valid_rows, x_stream, tid);
    cp_async_commit();

    float acc[16][4];
    constexpr int PREF = (MIN_CTAS >= 3) ? 1 : 4;
    gemm_16xN_ldg<8, 8, PREF, true>(acc, x_reg, W_ldg_all + lane);

    cp_async_wait<0>();
    __syncthreads();

    load_a_from_smem_128(x_reg, sio, warp_id, lane);

    // LN1 -> msg_reg (NO barrier needed afterwards — zero SMEM touched in entire MLP loop!)
    float inv_std0, inv_std1;
    quad_layernorm_stats(acc, eps1, inv_std0, inv_std1);

    uint32_t msg_reg[8][4];
    const __half2* n1_2 = reinterpret_cast<const __half2*>(N1);
    const __half2* b1_2 = reinterpret_cast<const __half2*>(B1);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c0 = 2 * k, c1 = 2 * k + 1;
        float2 s0 = __half22float2(n1_2[c0 * 4 + t]);
        float2 o0 = __half22float2(b1_2[c0 * 4 + t]);
        float2 s1 = __half22float2(n1_2[c1 * 4 + t]);
        float2 o1 = __half22float2(b1_2[c1 * 4 + t]);
        msg_reg[k][0] = pack_half2(__fmaf_rn(acc[c0][0] * inv_std0, s0.x, o0.x), __fmaf_rn(acc[c0][1] * inv_std0, s0.y, o0.y));
        msg_reg[k][1] = pack_half2(__fmaf_rn(acc[c0][2] * inv_std1, s0.x, o0.x), __fmaf_rn(acc[c0][3] * inv_std1, s0.y, o0.y));
        msg_reg[k][2] = pack_half2(__fmaf_rn(acc[c1][0] * inv_std0, s1.x, o1.x), __fmaf_rn(acc[c1][1] * inv_std0, s1.y, o1.y));
        msg_reg[k][3] = pack_half2(__fmaf_rn(acc[c1][2] * inv_std1, s1.x, o1.x), __fmaf_rn(acc[c1][3] * inv_std1, s1.y, o1.y));
    }

#pragma unroll
    for (int c = 0; c < 16; ++c) {
        acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
    }

    // Stage 1: ZERO-BARRIER MLP0 + interleaved GELU + MLP2 streaming W from L1.CONSTANT!
    const uint4* w_ptr = W_ldg_all + 2048 + lane;
    for (int tile = 0; tile < TILES; ++tile) {
        float h_reg[BN_TILES][4];
        gemm_16xN_ldg<8, BN_PAIRS, PREF, true>(h_reg, x_reg, w_ptr);
        gemm_16xN_ldg<8, BN_PAIRS, PREF, false>(h_reg, msg_reg, w_ptr + UP_U4);
        gemm_16x128_kBN_gelu_ldg<BN_TILES, PREF>(acc, h_reg, w_ptr + 2 * UP_U4);
        w_ptr += 2 * UP_U4 + DN_U4;
    }

    // Stage 2: LN2(acc) + Residual(x_reg) -> smem_io -> Coalesced Order scatter
    quad_layernorm_stats(acc, eps2, inv_std0, inv_std1);

    if (tid < valid_rows) dest_smem[tid] = Order[row0 + tid];
    __syncthreads(); // Ensure all warps finished reading smem_io (X) before overwriting with Y

    uint32_t* out_s = reinterpret_cast<uint32_t*>(smem_io);
    const __half2* n2_2 = reinterpret_cast<const __half2*>(N2);
    const __half2* b2_2 = reinterpret_cast<const __half2*>(B2);
    int r0 = warp_id * 16 + g;
    int r1 = r0 + 8;

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c0 = 2 * k, c1 = 2 * k + 1;
        float2 s0 = __half22float2(n2_2[c0 * 4 + t]);
        float2 o0 = __half22float2(b2_2[c0 * 4 + t]);
        float2 s1 = __half22float2(n2_2[c1 * 4 + t]);
        float2 o1 = __half22float2(b2_2[c1 * 4 + t]);
        __half2 xr0 = *reinterpret_cast<const __half2*>(&x_reg[k][0]);
        __half2 xr1 = *reinterpret_cast<const __half2*>(&x_reg[k][1]);
        __half2 xr2 = *reinterpret_cast<const __half2*>(&x_reg[k][2]);
        __half2 xr3 = *reinterpret_cast<const __half2*>(&x_reg[k][3]);
        __half2 n0 = __floats2half2_rn(__fmaf_rn(acc[c0][0] * inv_std0, s0.x, o0.x), __fmaf_rn(acc[c0][1] * inv_std0, s0.y, o0.y));
        __half2 n1 = __floats2half2_rn(__fmaf_rn(acc[c0][2] * inv_std1, s0.x, o0.x), __fmaf_rn(acc[c0][3] * inv_std1, s0.y, o0.y));
        __half2 n2 = __floats2half2_rn(__fmaf_rn(acc[c1][0] * inv_std0, s1.x, o1.x), __fmaf_rn(acc[c1][1] * inv_std0, s1.y, o1.y));
        __half2 n3 = __floats2half2_rn(__fmaf_rn(acc[c1][2] * inv_std1, s1.x, o1.x), __fmaf_rn(acc[c1][3] * inv_std1, s1.y, o1.y));
        __half2 y0 = __hadd2(n0, xr0);
        __half2 y1 = __hadd2(n1, xr1);
        __half2 y2 = __hadd2(n2, xr2);
        __half2 y3 = __hadd2(n3, xr3);
        out_s[(r0 * 16 + (c0 ^ g)) * 4 + t] = *reinterpret_cast<const uint32_t*>(&y0);
        out_s[(r1 * 16 + (c0 ^ g)) * 4 + t] = *reinterpret_cast<const uint32_t*>(&y1);
        out_s[(r0 * 16 + (c1 ^ g)) * 4 + t] = *reinterpret_cast<const uint32_t*>(&y2);
        out_s[(r1 * 16 + (c1 ^ g)) * 4 + t] = *reinterpret_cast<const uint32_t*>(&y3);
    }
    __syncthreads();

    uint4* y_base = reinterpret_cast<uint4*>(Y + static_cast<int64_t>(stream) * length * 128);
    const uint4* s_u4 = reinterpret_cast<const uint4*>(smem_io);
    int r_sub = tid >> 4;
    int c = tid & 15;
    constexpr int ROW_STEP = THREADS >> 4;
#pragma unroll
    for (int r = r_sub; r < BM; r += ROW_STEP) {
        if (r < valid_rows) {
            int dst_row = dest_smem[r];
            y_base[static_cast<int64_t>(dst_row) * 16 + c] = s_u4[r * 16 + (c ^ (r & 7))];
        }
    }
}

// ============================================================================
// M1 V7: BM=128 (4 warps, 2 M-tiles/warp = 32 rows/warp!), BN=32, 2 CTAs/SM,
//        48 KB SMEM, ZERO loop barriers, HALF L2 weight traffic (4 HMMAs/LDG!)
// ============================================================================
template <bool ENDPOINTS>
__global__ void __launch_bounds__(128, 2)
kernel_fused_ffn_ldg_2m(
    const half* __restrict__ X0,
    const half* __restrict__ X1,
    const half* __restrict__ X2,
    const half* __restrict__ X3,
    const half* __restrict__ A,
    const uint4* __restrict__ W_ldg32_all, // [W_merge (2048 u4), 32 x (W_up_src 512, W_up_msg 512, W_dn 512)]
    const half* __restrict__ N1,
    const half* __restrict__ B1,
    const half* __restrict__ N2,
    const half* __restrict__ B2,
    const int32_t* __restrict__ Order,
    half* __restrict__ Y,
    int length,
    float eps1,
    float eps2
) {
    // 32 KB (X: 128x128) + 16 KB (msg_lo: 128x64, reused for 2-pass epilogue 64x128) = 48 KB!
    __shared__ alignas(128) half smem_x[128 * 128];
    __shared__ alignas(128) half smem_m_lo[128 * 64];

    int row0 = blockIdx.x * 128;
    int stream = blockIdx.y;
    int valid_rows = min(128, length - row0);
    if (valid_rows <= 0) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    uint32_t sx = smem_u32(smem_x);
    uint32_t sm = smem_u32(smem_m_lo);
    const half* a_stream = A + static_cast<int64_t>(stream) * length * 128;

    // Precompute SMEM addresses for M-tile 0 (rows 0..63); M-tile 1 is constant +16384u / +8192u!
    uint32_t lane_r0 = static_cast<uint32_t>(warp_id * 16 + (lane & 15));
    uint32_t lane_c0 = static_cast<uint32_t>((lane >> 4) ^ (lane & 7));
    uint32_t sx_m0 = sx + lane_r0 * 256u;
    uint32_t sm_m0 = sm + lane_r0 * 128u;

    // Stage 0a: Load 128 rows of A -> smem_x
    cp_load_rows_128_pred<128, 128, false>(sx, a_stream + static_cast<int64_t>(row0) * 128, valid_rows, a_stream, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // Stage 0b: acc[2][16][4] = A @ W_merge^T (each uint4 weight drives 4 HMMAs!)
    float acc[2][16][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            acc[m][c][0] = 0.0f; acc[m][c][1] = 0.0f; acc[m][c][2] = 0.0f; acc[m][c][3] = 0.0f;
        }
    }
    {
        const uint4* wm = W_ldg32_all + lane;
        uint4 wbuf[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) wbuf[p] = ldg_nc_u4(wm + p * 32);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t c_swz = static_cast<uint32_t>(2 * k) ^ lane_c0;
            uint32_t a0[4], a1[4];
            ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sx_m0 + c_swz * 16u);
            ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sx_m0 + 16384u + c_swz * 16u);
#pragma unroll
            for (int n2 = 0; n2 < 8; ++n2) {
                int idx = k * 8 + n2;
                uint4 b_cur = wbuf[idx & 3];
                if (idx + 4 < 64) wbuf[idx & 3] = ldg_nc_u4(wm + (idx + 4) * 32);
                mma_m16n8k16_f32(acc[0][2 * n2][0], acc[0][2 * n2][1], acc[0][2 * n2][2], acc[0][2 * n2][3], a0[0], a0[1], a0[2], a0[3], b_cur.x, b_cur.y);
                mma_m16n8k16_f32(acc[0][2 * n2 + 1][0], acc[0][2 * n2 + 1][1], acc[0][2 * n2 + 1][2], acc[0][2 * n2 + 1][3], a0[0], a0[1], a0[2], a0[3], b_cur.z, b_cur.w);
                mma_m16n8k16_f32(acc[1][2 * n2][0], acc[1][2 * n2][1], acc[1][2 * n2][2], acc[1][2 * n2][3], a1[0], a1[1], a1[2], a1[3], b_cur.x, b_cur.y);
                mma_m16n8k16_f32(acc[1][2 * n2 + 1][0], acc[1][2 * n2 + 1][1], acc[1][2 * n2 + 1][2], acc[1][2 * n2 + 1][3], a1[0], a1[1], a1[2], a1[3], b_cur.z, b_cur.w);
            }
        }
    }
    __syncthreads();

    // Stage 0c: Overlap X (32 KB) HBM->smem_x with LN1 -> (smem_m_lo + msg_hi[2][4][4])!
    const half* x_stream = ENDPOINTS ? pick4(stream, X0, X1, X2, X3)
                                     : (X0 + static_cast<int64_t>(stream) * length * 128);
    cp_load_rows_128_pred<128, 128, false>(sx, x_stream + static_cast<int64_t>(row0) * 128, valid_rows, x_stream, tid);
    cp_async_commit();

    uint32_t msg_hi[2][4][4];
    uint32_t* mlo_s = reinterpret_cast<uint32_t*>(smem_m_lo);
    const __half2* n1_2 = reinterpret_cast<const __half2*>(N1);
    const __half2* b1_2 = reinterpret_cast<const __half2*>(B1);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        float inv_std0, inv_std1;
        quad_layernorm_stats(acc[m], eps1, inv_std0, inv_std1);
        int r0 = m * 64 + warp_id * 16 + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c0 = 2 * k, c1 = 2 * k + 1;
            float2 s0 = __half22float2(n1_2[c0 * 4 + t]);
            float2 o0 = __half22float2(b1_2[c0 * 4 + t]);
            float2 s1 = __half22float2(n1_2[c1 * 4 + t]);
            float2 o1 = __half22float2(b1_2[c1 * 4 + t]);
            mlo_s[(r0 * 8 + (c0 ^ g)) * 4 + t] = pack_half2(__fmaf_rn(acc[m][c0][0] * inv_std0, s0.x, o0.x), __fmaf_rn(acc[m][c0][1] * inv_std0, s0.y, o0.y));
            mlo_s[(r1 * 8 + (c0 ^ g)) * 4 + t] = pack_half2(__fmaf_rn(acc[m][c0][2] * inv_std1, s0.x, o0.x), __fmaf_rn(acc[m][c0][3] * inv_std1, s0.y, o0.y));
            mlo_s[(r0 * 8 + (c1 ^ g)) * 4 + t] = pack_half2(__fmaf_rn(acc[m][c1][0] * inv_std0, s1.x, o1.x), __fmaf_rn(acc[m][c1][1] * inv_std0, s1.y, o1.y));
            mlo_s[(r1 * 8 + (c1 ^ g)) * 4 + t] = pack_half2(__fmaf_rn(acc[m][c1][2] * inv_std1, s1.x, o1.x), __fmaf_rn(acc[m][c1][3] * inv_std1, s1.y, o1.y));
        }
#pragma unroll
        for (int k = 4; k < 8; ++k) {
            int c0 = 2 * k, c1 = 2 * k + 1;
            float2 s0 = __half22float2(n1_2[c0 * 4 + t]);
            float2 o0 = __half22float2(b1_2[c0 * 4 + t]);
            float2 s1 = __half22float2(n1_2[c1 * 4 + t]);
            float2 o1 = __half22float2(b1_2[c1 * 4 + t]);
            msg_hi[m][k - 4][0] = pack_half2(__fmaf_rn(acc[m][c0][0] * inv_std0, s0.x, o0.x), __fmaf_rn(acc[m][c0][1] * inv_std0, s0.y, o0.y));
            msg_hi[m][k - 4][1] = pack_half2(__fmaf_rn(acc[m][c0][2] * inv_std1, s0.x, o0.x), __fmaf_rn(acc[m][c0][3] * inv_std1, s0.y, o0.y));
            msg_hi[m][k - 4][2] = pack_half2(__fmaf_rn(acc[m][c1][0] * inv_std0, s1.x, o1.x), __fmaf_rn(acc[m][c1][1] * inv_std0, s1.y, o1.y));
            msg_hi[m][k - 4][3] = pack_half2(__fmaf_rn(acc[m][c1][2] * inv_std1, s1.x, o1.x), __fmaf_rn(acc[m][c1][3] * inv_std1, s1.y, o1.y));
        }
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            acc[m][c][0] = 0.0f; acc[m][c][1] = 0.0f; acc[m][c][2] = 0.0f; acc[m][c][3] = 0.0f;
        }
    }

    // Preload first WP uint4 weights of tile 0 BEFORE waiting on X!
    // WP=2 beats WP=3 by -13.3 us (128.2 TF) via lower reg pressure while still hiding LDG latency across 4 HMMAs/LDG!
    constexpr int WP = 2;
    const uint4* w_tile = W_ldg32_all + 2048 + lane;
    uint4 wbuf[WP];
#pragma unroll
    for (int p = 0; p < WP; ++p) wbuf[p] = ldg_nc_u4(w_tile + p * 32);

    cp_async_wait<0>();
    __syncthreads();

    // Stage 1: ZERO-BARRIER 32-tile BN=32 MLP0 + Interleaved GELU + MLP2 (4 HMMAs/LDG, static wbuf[WP] + LDSM overlap!)
    for (int tile = 0; tile < 32; ++tile) {
        float h_reg[2][4][4];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                h_reg[m][n][0] = 0.0f; h_reg[m][n][1] = 0.0f; h_reg[m][n][2] = 0.0f; h_reg[m][n][3] = 0.0f;
            }
        }

        uint32_t a0[4], a1[4];
        ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sx_m0 + lane_c0 * 16u);
        ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sx_m0 + 16384u + lane_c0 * 16u);

        // 1a: h_reg = X @ W_up_src^T (steps 0..15; compile-time wbuf[s % WP] + in-place LDSM overlap!)
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int s0 = 2 * k;
            uint4 b0 = wbuf[s0 % WP];
            wbuf[s0 % WP] = ldg_nc_u4(w_tile + (s0 + WP) * 32);
            uint4 b1 = wbuf[(s0 + 1) % WP];
            wbuf[(s0 + 1) % WP] = ldg_nc_u4(w_tile + (s0 + 1 + WP) * 32);

            mma_m16n8k16_f32(h_reg[0][0][0], h_reg[0][0][1], h_reg[0][0][2], h_reg[0][0][3], a0[0], a0[1], a0[2], a0[3], b0.x, b0.y);
            mma_m16n8k16_f32(h_reg[0][1][0], h_reg[0][1][1], h_reg[0][1][2], h_reg[0][1][3], a0[0], a0[1], a0[2], a0[3], b0.z, b0.w);
            mma_m16n8k16_f32(h_reg[0][2][0], h_reg[0][2][1], h_reg[0][2][2], h_reg[0][2][3], a0[0], a0[1], a0[2], a0[3], b1.x, b1.y);
            mma_m16n8k16_f32(h_reg[0][3][0], h_reg[0][3][1], h_reg[0][3][2], h_reg[0][3][3], a0[0], a0[1], a0[2], a0[3], b1.z, b1.w);
            if (k < 7) {
                uint32_t c_nxt = static_cast<uint32_t>(2 * (k + 1)) ^ lane_c0;
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sx_m0 + c_nxt * 16u);
            } else {
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sm_m0 + lane_c0 * 16u);
            }
            mma_m16n8k16_f32(h_reg[1][0][0], h_reg[1][0][1], h_reg[1][0][2], h_reg[1][0][3], a1[0], a1[1], a1[2], a1[3], b0.x, b0.y);
            mma_m16n8k16_f32(h_reg[1][1][0], h_reg[1][1][1], h_reg[1][1][2], h_reg[1][1][3], a1[0], a1[1], a1[2], a1[3], b0.z, b0.w);
            mma_m16n8k16_f32(h_reg[1][2][0], h_reg[1][2][1], h_reg[1][2][2], h_reg[1][2][3], a1[0], a1[1], a1[2], a1[3], b1.x, b1.y);
            mma_m16n8k16_f32(h_reg[1][3][0], h_reg[1][3][1], h_reg[1][3][2], h_reg[1][3][3], a1[0], a1[1], a1[2], a1[3], b1.z, b1.w);
            if (k < 7) {
                uint32_t c_nxt = static_cast<uint32_t>(2 * (k + 1)) ^ lane_c0;
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sx_m0 + 16384u + c_nxt * 16u);
            } else {
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sm_m0 + 8192u + lane_c0 * 16u);
            }
        }

        // 1b: h_reg += msg @ W_up_msg^T (steps 16..31; k=0..3 from smem_m_lo, k=4..7 from msg_hi regs)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int s0 = 16 + 2 * k;
            uint4 b0 = wbuf[s0 % WP];
            wbuf[s0 % WP] = ldg_nc_u4(w_tile + (s0 + WP) * 32);
            uint4 b1 = wbuf[(s0 + 1) % WP];
            wbuf[(s0 + 1) % WP] = ldg_nc_u4(w_tile + (s0 + 1 + WP) * 32);

            mma_m16n8k16_f32(h_reg[0][0][0], h_reg[0][0][1], h_reg[0][0][2], h_reg[0][0][3], a0[0], a0[1], a0[2], a0[3], b0.x, b0.y);
            mma_m16n8k16_f32(h_reg[0][1][0], h_reg[0][1][1], h_reg[0][1][2], h_reg[0][1][3], a0[0], a0[1], a0[2], a0[3], b0.z, b0.w);
            mma_m16n8k16_f32(h_reg[0][2][0], h_reg[0][2][1], h_reg[0][2][2], h_reg[0][2][3], a0[0], a0[1], a0[2], a0[3], b1.x, b1.y);
            mma_m16n8k16_f32(h_reg[0][3][0], h_reg[0][3][1], h_reg[0][3][2], h_reg[0][3][3], a0[0], a0[1], a0[2], a0[3], b1.z, b1.w);
            if (k < 3) {
                uint32_t c_nxt = static_cast<uint32_t>(2 * (k + 1)) ^ lane_c0;
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sm_m0 + c_nxt * 16u);
            }
            mma_m16n8k16_f32(h_reg[1][0][0], h_reg[1][0][1], h_reg[1][0][2], h_reg[1][0][3], a1[0], a1[1], a1[2], a1[3], b0.x, b0.y);
            mma_m16n8k16_f32(h_reg[1][1][0], h_reg[1][1][1], h_reg[1][1][2], h_reg[1][1][3], a1[0], a1[1], a1[2], a1[3], b0.z, b0.w);
            mma_m16n8k16_f32(h_reg[1][2][0], h_reg[1][2][1], h_reg[1][2][2], h_reg[1][2][3], a1[0], a1[1], a1[2], a1[3], b1.x, b1.y);
            mma_m16n8k16_f32(h_reg[1][3][0], h_reg[1][3][1], h_reg[1][3][2], h_reg[1][3][3], a1[0], a1[1], a1[2], a1[3], b1.z, b1.w);
            if (k < 3) {
                uint32_t c_nxt = static_cast<uint32_t>(2 * (k + 1)) ^ lane_c0;
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sm_m0 + 8192u + c_nxt * 16u);
            }
        }
        uint32_t act0[2][4], act1[2][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int s0 = 24 + 2 * k;
            uint4 b0 = wbuf[s0 % WP];
            wbuf[s0 % WP] = ldg_nc_u4(w_tile + (s0 + WP) * 32);
            uint4 b1 = wbuf[(s0 + 1) % WP];
            wbuf[(s0 + 1) % WP] = ldg_nc_u4(w_tile + (s0 + 1 + WP) * 32);

            mma_m16n8k16_f32(h_reg[0][0][0], h_reg[0][0][1], h_reg[0][0][2], h_reg[0][0][3], msg_hi[0][k][0], msg_hi[0][k][1], msg_hi[0][k][2], msg_hi[0][k][3], b0.x, b0.y);
            mma_m16n8k16_f32(h_reg[0][1][0], h_reg[0][1][1], h_reg[0][1][2], h_reg[0][1][3], msg_hi[0][k][0], msg_hi[0][k][1], msg_hi[0][k][2], msg_hi[0][k][3], b0.z, b0.w);
            mma_m16n8k16_f32(h_reg[0][2][0], h_reg[0][2][1], h_reg[0][2][2], h_reg[0][2][3], msg_hi[0][k][0], msg_hi[0][k][1], msg_hi[0][k][2], msg_hi[0][k][3], b1.x, b1.y);
            mma_m16n8k16_f32(h_reg[0][3][0], h_reg[0][3][1], h_reg[0][3][2], h_reg[0][3][3], msg_hi[0][k][0], msg_hi[0][k][1], msg_hi[0][k][2], msg_hi[0][k][3], b1.z, b1.w);
            if (k == 3) {
                // Overlap m=0 k=0 GELU with m=1 final HMMAs!
                act0[0][0] = pack_half2(gelu_f32(h_reg[0][0][0]), gelu_f32(h_reg[0][0][1]));
                act0[0][1] = pack_half2(gelu_f32(h_reg[0][0][2]), gelu_f32(h_reg[0][0][3]));
                act0[0][2] = pack_half2(gelu_f32(h_reg[0][1][0]), gelu_f32(h_reg[0][1][1]));
                act0[0][3] = pack_half2(gelu_f32(h_reg[0][1][2]), gelu_f32(h_reg[0][1][3]));
            }
            mma_m16n8k16_f32(h_reg[1][0][0], h_reg[1][0][1], h_reg[1][0][2], h_reg[1][0][3], msg_hi[1][k][0], msg_hi[1][k][1], msg_hi[1][k][2], msg_hi[1][k][3], b0.x, b0.y);
            mma_m16n8k16_f32(h_reg[1][1][0], h_reg[1][1][1], h_reg[1][1][2], h_reg[1][1][3], msg_hi[1][k][0], msg_hi[1][k][1], msg_hi[1][k][2], msg_hi[1][k][3], b0.z, b0.w);
            mma_m16n8k16_f32(h_reg[1][2][0], h_reg[1][2][1], h_reg[1][2][2], h_reg[1][2][3], msg_hi[1][k][0], msg_hi[1][k][1], msg_hi[1][k][2], msg_hi[1][k][3], b1.x, b1.y);
            mma_m16n8k16_f32(h_reg[1][3][0], h_reg[1][3][1], h_reg[1][3][2], h_reg[1][3][3], msg_hi[1][k][0], msg_hi[1][k][1], msg_hi[1][k][2], msg_hi[1][k][3], b1.z, b1.w);
        }

        // 1c: acc += GELU(h_reg) @ W_dn^T (steps 32..47; interleave k=1 GELU across k=0!)
        act0[1][0] = pack_half2(gelu_f32(h_reg[1][0][0]), gelu_f32(h_reg[1][0][1]));
        act0[1][1] = pack_half2(gelu_f32(h_reg[1][0][2]), gelu_f32(h_reg[1][0][3]));
        act0[1][2] = pack_half2(gelu_f32(h_reg[1][1][0]), gelu_f32(h_reg[1][1][1]));
        act0[1][3] = pack_half2(gelu_f32(h_reg[1][1][2]), gelu_f32(h_reg[1][1][3]));
#pragma unroll
        for (int n2 = 0; n2 < 8; ++n2) {
            int s = 32 + n2;
            uint4 b_cur = wbuf[s % WP];
            wbuf[s % WP] = ldg_nc_u4(w_tile + (s + WP) * 32);
            mma_m16n8k16_f32(acc[0][2 * n2][0], acc[0][2 * n2][1], acc[0][2 * n2][2], acc[0][2 * n2][3], act0[0][0], act0[0][1], act0[0][2], act0[0][3], b_cur.x, b_cur.y);
            mma_m16n8k16_f32(acc[0][2 * n2 + 1][0], acc[0][2 * n2 + 1][1], acc[0][2 * n2 + 1][2], acc[0][2 * n2 + 1][3], act0[0][0], act0[0][1], act0[0][2], act0[0][3], b_cur.z, b_cur.w);
            if (n2 == 0) act1[0][0] = pack_half2(gelu_f32(h_reg[0][2][0]), gelu_f32(h_reg[0][2][1]));
            else if (n2 == 1) act1[0][1] = pack_half2(gelu_f32(h_reg[0][2][2]), gelu_f32(h_reg[0][2][3]));
            else if (n2 == 2) act1[0][2] = pack_half2(gelu_f32(h_reg[0][3][0]), gelu_f32(h_reg[0][3][1]));
            else if (n2 == 3) act1[0][3] = pack_half2(gelu_f32(h_reg[0][3][2]), gelu_f32(h_reg[0][3][3]));
            else if (n2 == 4) act1[1][0] = pack_half2(gelu_f32(h_reg[1][2][0]), gelu_f32(h_reg[1][2][1]));
            else if (n2 == 5) act1[1][1] = pack_half2(gelu_f32(h_reg[1][2][2]), gelu_f32(h_reg[1][2][3]));
            else if (n2 == 6) act1[1][2] = pack_half2(gelu_f32(h_reg[1][3][0]), gelu_f32(h_reg[1][3][1]));
            else act1[1][3] = pack_half2(gelu_f32(h_reg[1][3][2]), gelu_f32(h_reg[1][3][3]));
            mma_m16n8k16_f32(acc[1][2 * n2][0], acc[1][2 * n2][1], acc[1][2 * n2][2], acc[1][2 * n2][3], act0[1][0], act0[1][1], act0[1][2], act0[1][3], b_cur.x, b_cur.y);
            mma_m16n8k16_f32(acc[1][2 * n2 + 1][0], acc[1][2 * n2 + 1][1], acc[1][2 * n2 + 1][2], acc[1][2 * n2 + 1][3], act0[1][0], act0[1][1], act0[1][2], act0[1][3], b_cur.z, b_cur.w);
        }
#pragma unroll
        for (int n2 = 0; n2 < 8; ++n2) {
            int s = 40 + n2;
            uint4 b_cur = wbuf[s % WP];
            if (n2 < 8 - WP) {
                wbuf[s % WP] = ldg_nc_u4(w_tile + (s + WP) * 32);
            } else if (tile < 31) {
                wbuf[s % WP] = ldg_nc_u4(w_tile + (s + WP) * 32);
            }
            mma_m16n8k16_f32(acc[0][2 * n2][0], acc[0][2 * n2][1], acc[0][2 * n2][2], acc[0][2 * n2][3], act1[0][0], act1[0][1], act1[0][2], act1[0][3], b_cur.x, b_cur.y);
            mma_m16n8k16_f32(acc[0][2 * n2 + 1][0], acc[0][2 * n2 + 1][1], acc[0][2 * n2 + 1][2], acc[0][2 * n2 + 1][3], act1[0][0], act1[0][1], act1[0][2], act1[0][3], b_cur.z, b_cur.w);
            mma_m16n8k16_f32(acc[1][2 * n2][0], acc[1][2 * n2][1], acc[1][2 * n2][2], acc[1][2 * n2][3], act1[1][0], act1[1][1], act1[1][2], act1[1][3], b_cur.x, b_cur.y);
            mma_m16n8k16_f32(acc[1][2 * n2 + 1][0], acc[1][2 * n2 + 1][1], acc[1][2 * n2 + 1][2], acc[1][2 * n2 + 1][3], act1[1][0], act1[1][1], act1[1][2], act1[1][3], b_cur.z, b_cur.w);
        }
        w_tile += 48 * 32;
    }

    __syncthreads();
    int ep_tid = threadIdx.x;
    asm volatile("" : "+r"(ep_tid));
    int ep_warp = ep_tid >> 5;
    int ep_lane = ep_tid & 31;
    int ep_g = ep_lane >> 2;
    int ep_t = ep_lane & 3;
    uint32_t ep_lane_c0 = static_cast<uint32_t>((ep_lane >> 4) ^ (ep_lane & 7));
    uint32_t ep_sx_m0 = smem_u32(smem_x) + static_cast<uint32_t>(ep_warp * 16 + (ep_lane & 15)) * 256u;
    const __half2* n2_2 = reinterpret_cast<const __half2*>(N2);
    const __half2* b2_2 = reinterpret_cast<const __half2*>(B2);
    uint32_t* out_s = reinterpret_cast<uint32_t*>(smem_m_lo);
    uint4* y_base = reinterpret_cast<uint4*>(Y + static_cast<int64_t>(blockIdx.y) * length * 128);
    const uint4* s_u4 = reinterpret_cast<const uint4*>(smem_m_lo);
    int r_sub = ep_tid >> 4;
    int c_col = ep_tid & 15;
    int r0 = ep_warp * 16 + ep_g;
    int r1 = r0 + 8;
    int ep_row0 = blockIdx.x * 128;
    int ep_valid = min(128, length - ep_row0);

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        float inv_std0, inv_std1;
        quad_layernorm_stats(acc[m], eps2, inv_std0, inv_std1);
        uint32_t sx_m = m ? (ep_sx_m0 + 16384u) : ep_sx_m0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t c_swz = static_cast<uint32_t>(2 * k) ^ ep_lane_c0;
            uint32_t x0, x1, x2, x3;
            ldmatrix_x4(x0, x1, x2, x3, sx_m + c_swz * 16u);
            int c0 = 2 * k, c1 = 2 * k + 1;
            float2 s0 = __half22float2(n2_2[c0 * 4 + ep_t]);
            float2 o0 = __half22float2(b2_2[c0 * 4 + ep_t]);
            float2 s1 = __half22float2(n2_2[c1 * 4 + ep_t]);
            float2 o1 = __half22float2(b2_2[c1 * 4 + ep_t]);
            __half2 xr0 = *reinterpret_cast<const __half2*>(&x0);
            __half2 xr1 = *reinterpret_cast<const __half2*>(&x1);
            __half2 xr2 = *reinterpret_cast<const __half2*>(&x2);
            __half2 xr3 = *reinterpret_cast<const __half2*>(&x3);
            __half2 n0 = __floats2half2_rn(__fmaf_rn(acc[m][c0][0] * inv_std0, s0.x, o0.x), __fmaf_rn(acc[m][c0][1] * inv_std0, s0.y, o0.y));
            __half2 n1 = __floats2half2_rn(__fmaf_rn(acc[m][c0][2] * inv_std1, s0.x, o0.x), __fmaf_rn(acc[m][c0][3] * inv_std1, s0.y, o0.y));
            __half2 n2 = __floats2half2_rn(__fmaf_rn(acc[m][c1][0] * inv_std0, s1.x, o1.x), __fmaf_rn(acc[m][c1][1] * inv_std0, s1.y, o1.y));
            __half2 n3 = __floats2half2_rn(__fmaf_rn(acc[m][c1][2] * inv_std1, s1.x, o1.x), __fmaf_rn(acc[m][c1][3] * inv_std1, s1.y, o1.y));
            __half2 y0 = __hadd2(n0, xr0);
            __half2 y1 = __hadd2(n1, xr1);
            __half2 y2 = __hadd2(n2, xr2);
            __half2 y3 = __hadd2(n3, xr3);
            out_s[(r0 * 16 + (c0 ^ ep_g)) * 4 + ep_t] = *reinterpret_cast<const uint32_t*>(&y0);
            out_s[(r1 * 16 + (c0 ^ ep_g)) * 4 + ep_t] = *reinterpret_cast<const uint32_t*>(&y1);
            out_s[(r0 * 16 + (c1 ^ ep_g)) * 4 + ep_t] = *reinterpret_cast<const uint32_t*>(&y2);
            out_s[(r1 * 16 + (c1 ^ ep_g)) * 4 + ep_t] = *reinterpret_cast<const uint32_t*>(&y3);
        }
        __syncthreads();
        int m_off = m * 64;
#pragma unroll
        for (int r = r_sub; r < 64; r += 8) {
            if (m_off + r < ep_valid) {
                int dst_row = Order[ep_row0 + m_off + r];
                y_base[static_cast<int64_t>(dst_row) * 16 + c_col] = s_u4[r * 16 + (c_col ^ (r & 7))];
            }
        }
        if (m == 0) __syncthreads();
    }
}

// ============================================================================
// M2: SM89 Symmetric Coarse Global Correlation V4 (0-spill 128x128, 32KB SMEM, coalesced float4 Stats!)
// ============================================================================
__global__ void __launch_bounds__(256, 2)
kernel_global_corr_sym(
    const half* __restrict__ Q0,
    const half* __restrict__ Q1,
    float4* __restrict__ Stats,
    int L, int W, FastDiv fd_w, int qm, int kn
) {
    __shared__ alignas(128) half smem[2][2][128 * 32]; // 32 KB -> 2 CTAs/SM = 16 warps/SM + 64 KB L1!

    int mi = blockIdx.x;
    int nj = blockIdx.y;
    int m0 = mi * 128;
    int n0 = nj * 128;
    int valid_m = min(128, L - m0);
    int valid_n = min(128, L - n0);
    if (valid_m <= 0 || valid_n <= 0) return;
    bool full_tile = (valid_m == 128) && (valid_n == 128);

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1; // 0..3
    int warp_n = warp_id & 1;  // 0..1

    int r_sub = tid >> 2;
    int c = tid & 3;
    int c_swz = c ^ ((r_sub >> 1) & 3);
    uint32_t s_off0 = static_cast<uint32_t>((r_sub * 4 + c_swz) * 16);
    uint32_t s_off1 = s_off0 + 64u * 64u;

    auto load_stage = [&](int stage, int k_off) {
        uint32_t sq = smem_u32(smem[stage][0]);
        uint32_t sk = smem_u32(smem[stage][1]);
        if (full_tile) {
            cp_async_cg_16(sq + s_off0, Q0 + (m0 + r_sub) * 128 + k_off + c * 8);
            cp_async_cg_16(sq + s_off1, Q0 + (m0 + r_sub + 64) * 128 + k_off + c * 8);
            cp_async_cg_16(sk + s_off0, Q1 + (n0 + r_sub) * 128 + k_off + c * 8);
            cp_async_cg_16(sk + s_off1, Q1 + (n0 + r_sub + 64) * 128 + k_off + c * 8);
        } else {
            bool vm0 = r_sub < valid_m;
            bool vm1 = (r_sub + 64) < valid_m;
            bool vn0 = r_sub < valid_n;
            bool vn1 = (r_sub + 64) < valid_n;
            cp_async_cg_16_pred(sq + s_off0, vm0 ? (Q0 + (m0 + r_sub) * 128 + k_off + c * 8) : Q0, vm0);
            cp_async_cg_16_pred(sq + s_off1, vm1 ? (Q0 + (m0 + r_sub + 64) * 128 + k_off + c * 8) : Q0, vm1);
            cp_async_cg_16_pred(sk + s_off0, vn0 ? (Q1 + (n0 + r_sub) * 128 + k_off + c * 8) : Q1, vn0);
            cp_async_cg_16_pred(sk + s_off1, vn1 ? (Q1 + (n0 + r_sub + 64) * 128 + k_off + c * 8) : Q1, vn1);
        }
        cp_async_commit();
    };

    load_stage(0, 0);

    float s_reg[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            s_reg[m][n][0] = 0.0f; s_reg[m][n][1] = 0.0f;
            s_reg[m][n][2] = 0.0f; s_reg[m][n][3] = 0.0f;
        }

    uint32_t a_lane_r = static_cast<uint32_t>(warp_m * 32 + (lane & 15));
    uint32_t a_swz_p = static_cast<uint32_t>((lane >> 1) & 3);
    uint32_t a_c_half = static_cast<uint32_t>(lane >> 4);
    uint32_t b_lane_n = static_cast<uint32_t>(warp_n * 64 + (((lane >> 4) << 3) | (lane & 7)));
    uint32_t b_swz_p = static_cast<uint32_t>((lane & 7) >> 1);
    uint32_t b_c_half = static_cast<uint32_t>((lane >> 3) & 1);

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int cur = ks & 1;
        int nxt = cur ^ 1;
        if (ks < 3) {
            load_stage(nxt, (ks + 1) * 32);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        uint32_t q_base = smem_u32(smem[cur][0]);
        uint32_t k_base = smem_u32(smem[cur][1]);

#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            uint32_t a_cswz = (static_cast<uint32_t>(2 * kh) | a_c_half) ^ a_swz_p;
            uint32_t b_cswz = (static_cast<uint32_t>(2 * kh) | b_c_half) ^ b_swz_p;
            uint32_t a0[4], a1[4], bc[4], bn[4];
            ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], q_base + a_lane_r * 64u + a_cswz * 16u);
            ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], q_base + (a_lane_r + 16u) * 64u + a_cswz * 16u);
            uint32_t b_addr = k_base + b_lane_n * 64u + b_cswz * 16u;
            ldmatrix_x4(bc[0], bc[1], bc[2], bc[3], b_addr);
#pragma unroll
            for (int n2 = 0; n2 < 4; ++n2) {
                if (n2 + 1 < 4) ldmatrix_x4(bn[0], bn[1], bn[2], bn[3], b_addr + static_cast<uint32_t>((n2 + 1) * 16 * 64));
                mma_m16n8k16_f32(s_reg[0][2 * n2][0], s_reg[0][2 * n2][1], s_reg[0][2 * n2][2], s_reg[0][2 * n2][3], a0[0], a0[1], a0[2], a0[3], bc[0], bc[1]);
                mma_m16n8k16_f32(s_reg[0][2 * n2 + 1][0], s_reg[0][2 * n2 + 1][1], s_reg[0][2 * n2 + 1][2], s_reg[0][2 * n2 + 1][3], a0[0], a0[1], a0[2], a0[3], bc[2], bc[3]);
                mma_m16n8k16_f32(s_reg[1][2 * n2][0], s_reg[1][2 * n2][1], s_reg[1][2 * n2][2], s_reg[1][2 * n2][3], a1[0], a1[1], a1[2], a1[3], bc[0], bc[1]);
                mma_m16n8k16_f32(s_reg[1][2 * n2 + 1][0], s_reg[1][2 * n2 + 1][1], s_reg[1][2 * n2 + 1][2], s_reg[1][2 * n2 + 1][3], a1[0], a1[1], a1[2], a1[3], bc[2], bc[3]);
                bc[0] = bn[0]; bc[1] = bn[1]; bc[2] = bn[2]; bc[3] = bn[3];
            }
        }
        __syncthreads();
    }

    float* sm_f = reinterpret_cast<float*>(smem);
    float* sm_jx = sm_f;
    float* sm_jy = sm_f + 128;
    float* sm_ix = sm_f + 256;
    float* sm_iy = sm_f + 384;
    float* sm_max = sm_f + 512;
    float* sm_sum = sm_f + 1024;

    if (tid < 128) {
        uint32_t j = static_cast<uint32_t>(n0 + tid);
        uint32_t jy = fast_div_u32(j, fd_w);
        uint32_t jx = j - jy * static_cast<uint32_t>(W);
        sm_jx[tid] = static_cast<float>(jx);
        sm_jy[tid] = static_cast<float>(jy);
    } else {
        int k = tid - 128;
        uint32_t i = static_cast<uint32_t>(m0 + k);
        uint32_t iy = fast_div_u32(i, fd_w);
        uint32_t ix = i - iy * static_cast<uint32_t>(W);
        sm_ix[k] = static_cast<float>(ix);
        sm_iy[k] = static_cast<float>(iy);
    }

    int g = lane >> 2;
    int t = lane & 3;
    float ninf = neg_inf();

    // ---- Pass A: Row reduction (A -> B) ----
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        int r0 = warp_m * 32 + m * 16 + g;
        int r1 = r0 + 8;
        float mx0 = ninf, mx1 = ninf;
        if (full_tile) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                mx0 = fmaxf(mx0, fmaxf(s_reg[m][n][0], s_reg[m][n][1]));
                mx1 = fmaxf(mx1, fmaxf(s_reg[m][n][2], s_reg[m][n][3]));
            }
        } else {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                int col0 = warp_n * 64 + n * 8 + 2 * t;
                int col1 = col0 + 1;
                if (col0 < valid_n) { mx0 = fmaxf(mx0, s_reg[m][n][0]); mx1 = fmaxf(mx1, s_reg[m][n][2]); }
                if (col1 < valid_n) { mx0 = fmaxf(mx0, s_reg[m][n][1]); mx1 = fmaxf(mx1, s_reg[m][n][3]); }
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        if (t == 0) {
            sm_max[warp_n * 128 + r0] = mx0;
            sm_max[warp_n * 128 + r1] = mx1;
        }
    }
    __syncthreads();

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        int r0 = warp_m * 32 + m * 16 + g;
        int r1 = r0 + 8;
        float rm0 = fmaxf(sm_max[r0], sm_max[128 + r0]);
        float rm1 = fmaxf(sm_max[r1], sm_max[128 + r1]);
        float nms0 = -rm0 * SCALE_LOG2;
        float nms1 = -rm1 * SCALE_LOG2;
        float d0 = 0.0f, sx0 = 0.0f, sy0 = 0.0f;
        float d1 = 0.0f, sx1 = 0.0f, sy1 = 0.0f;
        if (full_tile) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                int col0 = warp_n * 64 + n * 8 + 2 * t;
                int col1 = col0 + 1;
                float vx0 = sm_jx[col0], vy0 = sm_jy[col0];
                float vx1 = sm_jx[col1], vy1 = sm_jy[col1];
                float p0 = exp2_approx(__fmaf_rn(s_reg[m][n][0], SCALE_LOG2, nms0));
                float p1 = exp2_approx(__fmaf_rn(s_reg[m][n][1], SCALE_LOG2, nms0));
                float p2 = exp2_approx(__fmaf_rn(s_reg[m][n][2], SCALE_LOG2, nms1));
                float p3 = exp2_approx(__fmaf_rn(s_reg[m][n][3], SCALE_LOG2, nms1));
                d0 += p0 + p1; sx0 = __fmaf_rn(p0, vx0, __fmaf_rn(p1, vx1, sx0)); sy0 = __fmaf_rn(p0, vy0, __fmaf_rn(p1, vy1, sy0));
                d1 += p2 + p3; sx1 = __fmaf_rn(p2, vx0, __fmaf_rn(p3, vx1, sx1)); sy1 = __fmaf_rn(p2, vy0, __fmaf_rn(p3, vy1, sy1));
            }
        } else {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                int col0 = warp_n * 64 + n * 8 + 2 * t;
                int col1 = col0 + 1;
                if (col0 < valid_n) {
                    float vx = sm_jx[col0], vy = sm_jy[col0];
                    float p0 = exp2_approx(__fmaf_rn(s_reg[m][n][0], SCALE_LOG2, nms0));
                    float p2 = exp2_approx(__fmaf_rn(s_reg[m][n][2], SCALE_LOG2, nms1));
                    d0 += p0; sx0 = __fmaf_rn(p0, vx, sx0); sy0 = __fmaf_rn(p0, vy, sy0);
                    d1 += p2; sx1 = __fmaf_rn(p2, vx, sx1); sy1 = __fmaf_rn(p2, vy, sy1);
                }
                if (col1 < valid_n) {
                    float vx = sm_jx[col1], vy = sm_jy[col1];
                    float p1 = exp2_approx(__fmaf_rn(s_reg[m][n][1], SCALE_LOG2, nms0));
                    float p3 = exp2_approx(__fmaf_rn(s_reg[m][n][3], SCALE_LOG2, nms1));
                    d0 += p1; sx0 = __fmaf_rn(p1, vx, sx0); sy0 = __fmaf_rn(p1, vy, sy0);
                    d1 += p3; sx1 = __fmaf_rn(p3, vx, sx1); sy1 = __fmaf_rn(p3, vy, sy1);
                }
            }
        }
        d0 += __shfl_xor_sync(0xffffffff, d0, 1); d0 += __shfl_xor_sync(0xffffffff, d0, 2);
        sx0 += __shfl_xor_sync(0xffffffff, sx0, 1); sx0 += __shfl_xor_sync(0xffffffff, sx0, 2);
        sy0 += __shfl_xor_sync(0xffffffff, sy0, 1); sy0 += __shfl_xor_sync(0xffffffff, sy0, 2);
        d1 += __shfl_xor_sync(0xffffffff, d1, 1); d1 += __shfl_xor_sync(0xffffffff, d1, 2);
        sx1 += __shfl_xor_sync(0xffffffff, sx1, 1); sx1 += __shfl_xor_sync(0xffffffff, sx1, 2);
        sy1 += __shfl_xor_sync(0xffffffff, sy1, 1); sy1 += __shfl_xor_sync(0xffffffff, sy1, 2);
        if (t == 0) {
            int base = warp_n * 384;
            sm_sum[base + r0] = d0; sm_sum[base + 128 + r0] = sx0; sm_sum[base + 256 + r0] = sy0;
            sm_sum[base + r1] = d1; sm_sum[base + 128 + r1] = sx1; sm_sum[base + 256 + r1] = sy1;
        }
    }
    __syncthreads();

    if (tid < valid_m) {
        float rm = fmaxf(sm_max[tid], sm_max[128 + tid]);
        float d = sm_sum[tid] + sm_sum[384 + tid];
        float sx = sm_sum[128 + tid] + sm_sum[384 + 128 + tid];
        float sy = sm_sum[256 + tid] + sm_sum[384 + 256 + tid];
        Stats[static_cast<int64_t>(nj) * L + (m0 + tid)] = make_float4(rm * SCALE_LOG2, d, sx, sy);
    }
    __syncthreads();

    // ---- Pass B: Column reduction (B -> A) ----
    int r00 = warp_m * 32 + g;
    int r01 = r00 + 8;
    int r10 = r00 + 16;
    int r11 = r00 + 24;
    bool v00 = r00 < valid_m, v01 = r01 < valid_m, v10 = r10 < valid_m, v11 = r11 < valid_m;

#pragma unroll
    for (int n = 0; n < 8; ++n) {
        int col0 = warp_n * 64 + n * 8 + 2 * t;
        int col1 = col0 + 1;
        float cm0, cm1;
        if (full_tile) {
            cm0 = fmaxf(fmaxf(s_reg[0][n][0], s_reg[0][n][2]), fmaxf(s_reg[1][n][0], s_reg[1][n][2]));
            cm1 = fmaxf(fmaxf(s_reg[0][n][1], s_reg[0][n][3]), fmaxf(s_reg[1][n][1], s_reg[1][n][3]));
        } else {
            cm0 = ninf; cm1 = ninf;
            if (v00) { cm0 = fmaxf(cm0, s_reg[0][n][0]); cm1 = fmaxf(cm1, s_reg[0][n][1]); }
            if (v01) { cm0 = fmaxf(cm0, s_reg[0][n][2]); cm1 = fmaxf(cm1, s_reg[0][n][3]); }
            if (v10) { cm0 = fmaxf(cm0, s_reg[1][n][0]); cm1 = fmaxf(cm1, s_reg[1][n][1]); }
            if (v11) { cm0 = fmaxf(cm0, s_reg[1][n][2]); cm1 = fmaxf(cm1, s_reg[1][n][3]); }
        }
        cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffff, cm0, 4));
        cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffff, cm0, 8));
        cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffff, cm0, 16));
        cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffff, cm1, 4));
        cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffff, cm1, 8));
        cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffff, cm1, 16));
        if (g == 0) {
            sm_max[warp_m * 128 + col0] = cm0;
            sm_max[warp_m * 128 + col1] = cm1;
        }
    }
    __syncthreads();

    float ix00 = v00 ? sm_ix[r00] : 0.0f, iy00 = v00 ? sm_iy[r00] : 0.0f;
    float ix01 = v01 ? sm_ix[r01] : 0.0f, iy01 = v01 ? sm_iy[r01] : 0.0f;
    float ix10 = v10 ? sm_ix[r10] : 0.0f, iy10 = v10 ? sm_iy[r10] : 0.0f;
    float ix11 = v11 ? sm_ix[r11] : 0.0f, iy11 = v11 ? sm_iy[r11] : 0.0f;

#pragma unroll
    for (int n = 0; n < 8; ++n) {
        int col0 = warp_n * 64 + n * 8 + 2 * t;
        int col1 = col0 + 1;
        float cm0 = fmaxf(fmaxf(sm_max[col0], sm_max[128 + col0]), fmaxf(sm_max[256 + col0], sm_max[384 + col0]));
        float cm1 = fmaxf(fmaxf(sm_max[col1], sm_max[128 + col1]), fmaxf(sm_max[256 + col1], sm_max[384 + col1]));
        float nms0 = -cm0 * SCALE_LOG2;
        float nms1 = -cm1 * SCALE_LOG2;

        float d0 = 0.0f, sx0 = 0.0f, sy0 = 0.0f;
        float d1 = 0.0f, sx1 = 0.0f, sy1 = 0.0f;
        if (full_tile) {
            float p00 = exp2_approx(__fmaf_rn(s_reg[0][n][0], SCALE_LOG2, nms0));
            float p01 = exp2_approx(__fmaf_rn(s_reg[0][n][2], SCALE_LOG2, nms0));
            float p10 = exp2_approx(__fmaf_rn(s_reg[1][n][0], SCALE_LOG2, nms0));
            float p11 = exp2_approx(__fmaf_rn(s_reg[1][n][2], SCALE_LOG2, nms0));
            d0 = (p00 + p01) + (p10 + p11);
            sx0 = __fmaf_rn(p11, ix11, __fmaf_rn(p10, ix10, __fmaf_rn(p01, ix01, p00 * ix00)));
            sy0 = __fmaf_rn(p11, iy11, __fmaf_rn(p10, iy10, __fmaf_rn(p01, iy01, p00 * iy00)));

            float q00 = exp2_approx(__fmaf_rn(s_reg[0][n][1], SCALE_LOG2, nms1));
            float q01 = exp2_approx(__fmaf_rn(s_reg[0][n][3], SCALE_LOG2, nms1));
            float q10 = exp2_approx(__fmaf_rn(s_reg[1][n][1], SCALE_LOG2, nms1));
            float q11 = exp2_approx(__fmaf_rn(s_reg[1][n][3], SCALE_LOG2, nms1));
            d1 = (q00 + q01) + (q10 + q11);
            sx1 = __fmaf_rn(q11, ix11, __fmaf_rn(q10, ix10, __fmaf_rn(q01, ix01, q00 * ix00)));
            sy1 = __fmaf_rn(q11, iy11, __fmaf_rn(q10, iy10, __fmaf_rn(q01, iy01, q00 * iy00)));
        } else {
            if (v00) {
                float p0 = exp2_approx(__fmaf_rn(s_reg[0][n][0], SCALE_LOG2, nms0));
                float p1 = exp2_approx(__fmaf_rn(s_reg[0][n][1], SCALE_LOG2, nms1));
                d0 += p0; sx0 = __fmaf_rn(p0, ix00, sx0); sy0 = __fmaf_rn(p0, iy00, sy0);
                d1 += p1; sx1 = __fmaf_rn(p1, ix00, sx1); sy1 = __fmaf_rn(p1, iy00, sy1);
            }
            if (v01) {
                float p0 = exp2_approx(__fmaf_rn(s_reg[0][n][2], SCALE_LOG2, nms0));
                float p1 = exp2_approx(__fmaf_rn(s_reg[0][n][3], SCALE_LOG2, nms1));
                d0 += p0; sx0 = __fmaf_rn(p0, ix01, sx0); sy0 = __fmaf_rn(p0, iy01, sy0);
                d1 += p1; sx1 = __fmaf_rn(p1, ix01, sx1); sy1 = __fmaf_rn(p1, iy01, sy1);
            }
            if (v10) {
                float p0 = exp2_approx(__fmaf_rn(s_reg[1][n][0], SCALE_LOG2, nms0));
                float p1 = exp2_approx(__fmaf_rn(s_reg[1][n][1], SCALE_LOG2, nms1));
                d0 += p0; sx0 = __fmaf_rn(p0, ix10, sx0); sy0 = __fmaf_rn(p0, iy10, sy0);
                d1 += p1; sx1 = __fmaf_rn(p1, ix10, sx1); sy1 = __fmaf_rn(p1, iy10, sy1);
            }
            if (v11) {
                float p0 = exp2_approx(__fmaf_rn(s_reg[1][n][2], SCALE_LOG2, nms0));
                float p1 = exp2_approx(__fmaf_rn(s_reg[1][n][3], SCALE_LOG2, nms1));
                d0 += p0; sx0 = __fmaf_rn(p0, ix11, sx0); sy0 = __fmaf_rn(p0, iy11, sy0);
                d1 += p1; sx1 = __fmaf_rn(p1, ix11, sx1); sy1 = __fmaf_rn(p1, iy11, sy1);
            }
        }
        d0 += __shfl_xor_sync(0xffffffff, d0, 4); d0 += __shfl_xor_sync(0xffffffff, d0, 8); d0 += __shfl_xor_sync(0xffffffff, d0, 16);
        sx0 += __shfl_xor_sync(0xffffffff, sx0, 4); sx0 += __shfl_xor_sync(0xffffffff, sx0, 8); sx0 += __shfl_xor_sync(0xffffffff, sx0, 16);
        sy0 += __shfl_xor_sync(0xffffffff, sy0, 4); sy0 += __shfl_xor_sync(0xffffffff, sy0, 8); sy0 += __shfl_xor_sync(0xffffffff, sy0, 16);
        d1 += __shfl_xor_sync(0xffffffff, d1, 4); d1 += __shfl_xor_sync(0xffffffff, d1, 8); d1 += __shfl_xor_sync(0xffffffff, d1, 16);
        sx1 += __shfl_xor_sync(0xffffffff, sx1, 4); sx1 += __shfl_xor_sync(0xffffffff, sx1, 8); sx1 += __shfl_xor_sync(0xffffffff, sx1, 16);
        sy1 += __shfl_xor_sync(0xffffffff, sy1, 4); sy1 += __shfl_xor_sync(0xffffffff, sy1, 8); sy1 += __shfl_xor_sync(0xffffffff, sy1, 16);
        if (g == 0) {
            int base = warp_m * 384;
            sm_sum[base + col0] = d0; sm_sum[base + 128 + col0] = sx0; sm_sum[base + 256 + col0] = sy0;
            sm_sum[base + col1] = d1; sm_sum[base + 128 + col1] = sx1; sm_sum[base + 256 + col1] = sy1;
        }
    }
    __syncthreads();

    if (tid < valid_n) {
        float cm = fmaxf(fmaxf(sm_max[tid], sm_max[128 + tid]), fmaxf(sm_max[256 + tid], sm_max[384 + tid]));
        float d = sm_sum[tid] + sm_sum[384 + tid] + sm_sum[768 + tid] + sm_sum[1152 + tid];
        float sx = sm_sum[128 + tid] + sm_sum[384 + 128 + tid] + sm_sum[768 + 128 + tid] + sm_sum[1152 + 128 + tid];
        float sy = sm_sum[256 + tid] + sm_sum[384 + 256 + tid] + sm_sum[768 + 256 + tid] + sm_sum[1152 + 256 + tid];
        Stats[static_cast<int64_t>(kn + mi) * L + (n0 + tid)] = make_float4(cm * SCALE_LOG2, d, sx, sy);
    }
}

template <bool SUBTRACT_COORD>
__global__ void __launch_bounds__(128, 4)
kernel_merge_stats(
    const float4* __restrict__ Stats,
    float* __restrict__ Out,
    int L, int W, FastDiv fd_w, int parts, int base_part_stride
) {
    int i = blockIdx.x * 128 + threadIdx.x;
    int b = blockIdx.y;
    if (i >= L) return;

    const float4* base = Stats + static_cast<int64_t>(b * base_part_stride) * L + i;

    float4 s0 = base[0];
    float m = s0.x, d = s0.y, sx = s0.z, sy = s0.w;
    for (int p = 1; p < parts; ++p) {
        float4 sp = base[static_cast<int64_t>(p) * L];
        float m_new = fmaxf(m, sp.x);
        float a_old = exp2_approx(m - m_new);
        float a_new = exp2_approx(sp.x - m_new);
        d = d * a_old + sp.y * a_new;
        sx = sx * a_old + sp.z * a_new;
        sy = sy * a_old + sp.w * a_new;
        m = m_new;
    }
    float inv = rcp_nr(d);
    float ox = sx * inv;
    float oy = sy * inv;
    if constexpr (SUBTRACT_COORD) {
        uint32_t iy = fast_div_u32(static_cast<uint32_t>(i), fd_w);
        uint32_t ix = static_cast<uint32_t>(i) - iy * static_cast<uint32_t>(W);
        ox -= static_cast<float>(ix);
        oy -= static_cast<float>(iy);
    }
    Out[(b * 2) * L + i] = ox;
    Out[(b * 2 + 1) * L + i] = oy;
}

// ============================================================================
// M3: Fused Coarse Prop QK + Online-Softmax Global Flow Prop V2 + Upsample2x*2
// ============================================================================
__global__ void __launch_bounds__(128, 2)
kernel_coarse_prop_qk(
    const half* __restrict__ X,
    const half* __restrict__ W_q,
    const half* __restrict__ b_q,
    const half* __restrict__ W_k,
    const half* __restrict__ b_k,
    half* __restrict__ Q_out,
    half* __restrict__ K_out,
    int L
) {
    __shared__ alignas(128) half smem[2][8192];
    int row0 = blockIdx.x * 64;
    int b = blockIdx.y;
    int valid_rows = min(64, L - row0);
    if (valid_rows <= 0) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    uint32_t buf0 = smem_u32(smem[0]);
    uint32_t buf1 = smem_u32(smem[1]);

    const half* x_stream = X + static_cast<int64_t>(b) * L * 128;
    cp_load_rows_128_pred<128, 64, false>(buf0, x_stream + static_cast<int64_t>(row0) * 128, valid_rows, x_stream, tid);
    cp_load_mat64x128<128, true>(buf1, W_q, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t a_reg[8][4];
    load_a_from_smem_128(a_reg, buf0, warp_id, lane);
    __syncthreads();

    cp_load_mat64x128<128, true>(buf0, W_q + 64 * 128, tid);
    cp_async_commit();

    float acc[16][4];
    gemm_16xN_k128_areg<8, true>(acc, a_reg, buf1, lane);
    cp_async_wait<0>();
    __syncthreads();

    cp_load_mat64x128<128, true>(buf1, W_k, tid);
    cp_async_commit();
    gemm_16xN_k128_areg<8, true>(acc + 8, a_reg, buf0, lane);

    const __half2* bq2 = reinterpret_cast<const __half2*>(b_q);
    uint32_t* s0_u32 = reinterpret_cast<uint32_t*>(smem[0]);
    int r0 = warp_id * 16 + g, r1 = r0 + 8;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c0 = 2 * k, c1 = 2 * k + 1;
        float2 b0 = __half22float2(bq2[c0 * 4 + t]);
        float2 b1 = __half22float2(bq2[c1 * 4 + t]);
        uint32_t u0 = pack_half2(acc[c0][0] + b0.x, acc[c0][1] + b0.y);
        uint32_t u1 = pack_half2(acc[c0][2] + b0.x, acc[c0][3] + b0.y);
        uint32_t u2 = pack_half2(acc[c1][0] + b1.x, acc[c1][1] + b1.y);
        uint32_t u3 = pack_half2(acc[c1][2] + b1.x, acc[c1][3] + b1.y);
        a_reg[k][0] = u0; a_reg[k][1] = u1; a_reg[k][2] = u2; a_reg[k][3] = u3;
        s0_u32[(r0 * 16 + (c0 ^ g)) * 4 + t] = u0;
        s0_u32[(r1 * 16 + (c0 ^ g)) * 4 + t] = u1;
        s0_u32[(r0 * 16 + (c1 ^ g)) * 4 + t] = u2;
        s0_u32[(r1 * 16 + (c1 ^ g)) * 4 + t] = u3;
    }
    cp_async_wait<0>();
    __syncthreads();

    {
        uint4* q_dst = reinterpret_cast<uint4*>(Q_out + (static_cast<int64_t>(b) * L + row0) * 128);
        const uint4* s_u4 = reinterpret_cast<const uint4*>(smem[0]);
        int r_sub = tid >> 4, c = tid & 15, c_swz = c ^ (r_sub & 7);
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            int r = it * 8 + r_sub;
            if (r < valid_rows) q_dst[r * 16 + c] = s_u4[r * 16 + c_swz];
        }
    }
    __syncthreads();

    cp_load_mat64x128<128, true>(buf0, W_k + 64 * 128, tid);
    cp_async_commit();
    gemm_16xN_k128_areg<8, true>(acc, a_reg, buf1, lane);
    cp_async_wait<0>();
    __syncthreads();
    gemm_16xN_k128_areg<8, true>(acc + 8, a_reg, buf0, lane);
    __syncthreads();

    const __half2* bk2 = reinterpret_cast<const __half2*>(b_k);
    uint32_t* s1_u32 = reinterpret_cast<uint32_t*>(smem[1]);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c0 = 2 * k, c1 = 2 * k + 1;
        float2 b0 = __half22float2(bk2[c0 * 4 + t]);
        float2 b1 = __half22float2(bk2[c1 * 4 + t]);
        s1_u32[(r0 * 16 + (c0 ^ g)) * 4 + t] = pack_half2(acc[c0][0] + b0.x, acc[c0][1] + b0.y);
        s1_u32[(r1 * 16 + (c0 ^ g)) * 4 + t] = pack_half2(acc[c0][2] + b0.x, acc[c0][3] + b0.y);
        s1_u32[(r0 * 16 + (c1 ^ g)) * 4 + t] = pack_half2(acc[c1][0] + b1.x, acc[c1][1] + b1.y);
        s1_u32[(r1 * 16 + (c1 ^ g)) * 4 + t] = pack_half2(acc[c1][2] + b1.x, acc[c1][3] + b1.y);
    }
    __syncthreads();

    uint4* k_dst = reinterpret_cast<uint4*>(K_out + (static_cast<int64_t>(b) * L + row0) * 128);
    const uint4* s_u4 = reinterpret_cast<const uint4*>(smem[1]);
    int r_sub = tid >> 4, c = tid & 15, c_swz = c ^ (r_sub & 7);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r = it * 8 + r_sub;
        if (r < valid_rows) k_dst[r * 16 + c] = s_u4[r * 16 + c_swz];
    }
}

// M3 V4/V5: BM=64 (128T, 3 CTAs/SM=12w) OR BM=128 (256T, 2 CTAs/SM=16w, HALF K L2 & cp.async!)
template <int SPLIT_K, int BM = 64>
__global__ void __launch_bounds__((BM == 128) ? 256 : 128, (BM == 128) ? 2 : 3)
kernel_global_prop(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const float* __restrict__ Flow,
    float4* __restrict__ Stats,
    float* __restrict__ Out,
    int L
) {
    constexpr int THREADS = (BM == 128) ? 256 : 128;
    __shared__ alignas(128) half smem_k[2][64 * 128];
    __shared__ alignas(16) float smem_vx[2][64];
    __shared__ alignas(16) float smem_vy[2][64];

    int row0 = blockIdx.x * BM;
    int part = (SPLIT_K > 1) ? blockIdx.y : 0;
    int b = (SPLIT_K > 1) ? blockIdx.z : blockIdx.y;
    int valid_rows = min(BM, L - row0);
    if (valid_rows <= 0) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int total_tiles = (L + 63) >> 6;
    int tile_lo = (SPLIT_K > 1) ? ((part * total_tiles) / SPLIT_K) : 0;
    int tile_hi = (SPLIT_K > 1) ? (((part + 1) * total_tiles) / SPLIT_K) : total_tiles;
    if (tile_lo >= tile_hi) {
        if constexpr (SPLIT_K > 1) {
            if (t == 0) {
                int r0 = warp_id * 16 + g;
                int r1 = r0 + 8;
                float4* dst = Stats + static_cast<int64_t>(b * SPLIT_K + part) * L;
                float4 zero_stat = make_float4(-1.0e30f, 0.0f, 0.0f, 0.0f);
                if (r0 < valid_rows) dst[row0 + r0] = zero_stat;
                if (r1 < valid_rows) dst[row0 + r1] = zero_stat;
            }
        }
        return;
    }

    const half* q_stream = Q + static_cast<int64_t>(b) * L * 128;
    const half* k_stream = K + static_cast<int64_t>(b) * L * 128;
    const float* fx_stream = Flow + static_cast<int64_t>(b * 2) * L;
    const float* fy_stream = Flow + static_cast<int64_t>(b * 2 + 1) * L;

    uint32_t bk0 = smem_u32(smem_k[0]);
    uint32_t bk1 = smem_u32(smem_k[1]);

    cp_load_rows_128_pred<THREADS, BM, false>(bk0, q_stream + static_cast<int64_t>(row0) * 128, valid_rows, q_stream, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t q_reg[8][4];
    load_a_from_smem_128(q_reg, bk0, warp_id, lane);
    __syncthreads();

    auto load_k_tile = [&](int stage, int tile_idx) {
        int k0 = tile_idx * 64;
        int rem = L - k0;
        uint32_t dst_k = stage ? bk1 : bk0;
        if (rem >= 64) {
            cp_load_mat64x128<THREADS, false>(dst_k, k_stream + static_cast<int64_t>(k0) * 128, tid);
        } else {
            cp_load_rows_128_pred<THREADS, 64, false>(dst_k, k_stream + static_cast<int64_t>(k0) * 128, rem, k_stream, tid);
        }
        cp_async_commit();
        if (tid < 64) {
            bool v = (k0 + tid) < L;
            smem_vx[stage][tid] = v ? fx_stream[k0 + tid] : 0.0f;
            smem_vy[stage][tid] = v ? fy_stream[k0 + tid] : 0.0f;
        }
    };

    load_k_tile(0, tile_lo);

    float m0 = neg_inf(), m1 = neg_inf();
    float l0 = 0.0f, l1 = 0.0f;
    float ax0 = 0.0f, ax1 = 0.0f;
    float ay0 = 0.0f, ay1 = 0.0f;
    float ninf = neg_inf();

    auto body_step = [&](int step, bool is_first, bool check_tail) {
        int tile_idx = tile_lo + step;
        int cur = step & 1;
        int nxt = cur ^ 1;
        if (step + 1 < tile_hi - tile_lo) {
            load_k_tile(nxt, tile_idx + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        uint32_t k_cur = cur ? bk1 : bk0;
        float s_reg[8][4];
        gemm_16xN_k128_areg<8, true>(s_reg, q_reg, k_cur, lane);

        if (check_tail) {
            int rem = L - tile_idx * 64;
            if (rem < 64) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    int col0 = n * 8 + 2 * t;
                    int col1 = col0 + 1;
                    if (col0 >= rem) { s_reg[n][0] = ninf; s_reg[n][2] = ninf; }
                    if (col1 >= rem) { s_reg[n][1] = ninf; s_reg[n][3] = ninf; }
                }
            }
        }

        float tm0 = fmaxf(s_reg[0][0], s_reg[0][1]);
        float tm1 = fmaxf(s_reg[0][2], s_reg[0][3]);
#pragma unroll
        for (int n = 1; n < 8; ++n) {
            tm0 = fmaxf(tm0, fmaxf(s_reg[n][0], s_reg[n][1]));
            tm1 = fmaxf(tm1, fmaxf(s_reg[n][2], s_reg[n][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 2));

        if (is_first) {
            m0 = tm0; m1 = tm1;
        } else {
            float m0_new = fmaxf(m0, tm0);
            float m1_new = fmaxf(m1, tm1);
            float alpha0 = exp2_approx((m0 - m0_new) * SCALE_LOG2);
            float alpha1 = exp2_approx((m1 - m1_new) * SCALE_LOG2);
            l0 *= alpha0; ax0 *= alpha0; ay0 *= alpha0;
            l1 *= alpha1; ax1 *= alpha1; ay1 *= alpha1;
            m0 = m0_new; m1 = m1_new;
        }

        float nms0 = -m0 * SCALE_LOG2;
        float nms1 = -m1 * SCALE_LOG2;
        const float* vx_s = smem_vx[cur];
        const float* vy_s = smem_vy[cur];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            int col0 = n * 8 + 2 * t;
            int col1 = col0 + 1;
            float vx0 = vx_s[col0], vy0 = vy_s[col0];
            float vx1 = vx_s[col1], vy1 = vy_s[col1];
            float p0 = exp2_approx(__fmaf_rn(s_reg[n][0], SCALE_LOG2, nms0));
            float p1 = exp2_approx(__fmaf_rn(s_reg[n][1], SCALE_LOG2, nms0));
            float p2 = exp2_approx(__fmaf_rn(s_reg[n][2], SCALE_LOG2, nms1));
            float p3 = exp2_approx(__fmaf_rn(s_reg[n][3], SCALE_LOG2, nms1));
            l0 += p0 + p1;
            ax0 = __fmaf_rn(p0, vx0, __fmaf_rn(p1, vx1, ax0));
            ay0 = __fmaf_rn(p0, vy0, __fmaf_rn(p1, vy1, ay0));
            l1 += p2 + p3;
            ax1 = __fmaf_rn(p2, vx0, __fmaf_rn(p3, vx1, ax1));
            ay1 = __fmaf_rn(p2, vy0, __fmaf_rn(p3, vy1, ay1));
        }
        __syncthreads();
    };

    int num_steps = tile_hi - tile_lo;
    body_step(0, true, num_steps == 1);
    for (int step = 1; step < num_steps - 1; ++step) {
        body_step(step, false, false);
    }
    if (num_steps > 1) {
        body_step(num_steps - 1, false, true);
    }

    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    ax0 += __shfl_xor_sync(0xffffffff, ax0, 1); ax0 += __shfl_xor_sync(0xffffffff, ax0, 2);
    ay0 += __shfl_xor_sync(0xffffffff, ay0, 1); ay0 += __shfl_xor_sync(0xffffffff, ay0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    ax1 += __shfl_xor_sync(0xffffffff, ax1, 1); ax1 += __shfl_xor_sync(0xffffffff, ax1, 2);
    ay1 += __shfl_xor_sync(0xffffffff, ay1, 1); ay1 += __shfl_xor_sync(0xffffffff, ay1, 2);

    if (t == 0) {
        int r0 = warp_id * 16 + g;
        int r1 = r0 + 8;
        if constexpr (SPLIT_K == 1) {
            if (r0 < valid_rows) {
                float inv0 = rcp_nr(l0);
                Out[(b * 2) * L + row0 + r0] = ax0 * inv0;
                Out[(b * 2 + 1) * L + row0 + r0] = ay0 * inv0;
            }
            if (r1 < valid_rows) {
                float inv1 = rcp_nr(l1);
                Out[(b * 2) * L + row0 + r1] = ax1 * inv1;
                Out[(b * 2 + 1) * L + row0 + r1] = ay1 * inv1;
            }
        } else {
            float4* dst = Stats + static_cast<int64_t>(b * SPLIT_K + part) * L;
            if (r0 < valid_rows) {
                dst[row0 + r0] = make_float4(m0 * SCALE_LOG2, l0, ax0, ay0);
            }
            if (r1 < valid_rows) {
                dst[row0 + r1] = make_float4(m1 * SCALE_LOG2, l1, ax1, ay1);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
kernel_upsample2x_mul2(
    const float* __restrict__ In,
    float* __restrict__ Out,
    int H, int W, float scale_y, float scale_x
) {
    int out_w = W * 2;
    int out_h = H * 2;
    int ox = blockIdx.x * 32 + (threadIdx.x & 31);
    int oy = blockIdx.y * 8 + (threadIdx.x >> 5);
    int ch = blockIdx.z;
    if (ox >= out_w || oy >= out_h) return;

    float fy = static_cast<float>(oy) * scale_y;
    float fx = static_cast<float>(ox) * scale_x;
    int y0 = static_cast<int>(fy);
    int x0 = static_cast<int>(fx);
    int y1 = min(y0 + 1, H - 1);
    int x1 = min(x0 + 1, W - 1);
    float wy = fy - static_cast<float>(y0);
    float wx = fx - static_cast<float>(x0);

    const float* src = In + static_cast<int64_t>(ch) * H * W;
    float v00 = src[y0 * W + x0];
    float v01 = src[y0 * W + x1];
    float v10 = src[y1 * W + x0];
    float v11 = src[y1 * W + x1];
    float top = __fmaf_rn(v01 - v00, wx, v00);
    float bot = __fmaf_rn(v11 - v10, wx, v10);
    float val = __fmaf_rn(bot - top, wy, top) * 2.0f;
    Out[(static_cast<int64_t>(ch) * out_h + oy) * out_w + ox] = val;
}

// ============================================================================
// M5a & M5b: CUDA pack_windows & warped_sample
// ============================================================================
template <bool HWC>
__global__ void __launch_bounds__(128, 4)
kernel_pack_windows(
    const half* __restrict__ F,
    const half* __restrict__ WinPos,
    const int32_t* __restrict__ Map,
    half* __restrict__ Y,
    int W, FastDiv fd_w, int L, int win_len, FastDiv fd_win,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3
) {
    int tid = threadIdx.x;
    int tok_in_cta = tid >> 4;
    int c8 = tid & 15;
    int i = blockIdx.x * 8 + tok_in_cta;
    int b = blockIdx.y;
    if (i >= L) return;

    uint32_t ras = static_cast<uint32_t>(Map[i]);
    uint32_t h = fast_div_u32(ras, fd_w);
    uint32_t w = ras - h * static_cast<uint32_t>(W);
    uint32_t wq = fast_div_u32(static_cast<uint32_t>(i), fd_win);
    uint32_t win_i = static_cast<uint32_t>(i) - wq * static_cast<uint32_t>(win_len);

    uint4 pos_v = reinterpret_cast<const uint4*>(WinPos + win_i * 128)[c8];
    uint4 x_v;
    if constexpr (HWC) {
        const half* src = F + b * s0 + static_cast<int64_t>(h) * s2 + static_cast<int64_t>(w) * s3;
        x_v = reinterpret_cast<const uint4*>(src)[c8];
    } else {
        alignas(16) half tmp[8];
        const half* base = F + b * s0 + static_cast<int64_t>(h) * s2 + static_cast<int64_t>(w) * s3 + (c8 * 8) * s1;
#pragma unroll
        for (int k = 0; k < 8; ++k) tmp[k] = base[k * s1];
        x_v = *reinterpret_cast<const uint4*>(tmp);
    }

    __half2* xh = reinterpret_cast<__half2*>(&x_v);
    const __half2* ph = reinterpret_cast<const __half2*>(&pos_v);
#pragma unroll
    for (int k = 0; k < 4; ++k) xh[k] = __hadd2(xh[k], ph[k]);

    reinterpret_cast<uint4*>(Y + (static_cast<int64_t>(b) * L + i) * 128)[c8] = x_v;
}

template <bool HWC>
__global__ void __launch_bounds__(128, 4)
kernel_warped_sample(
    const half* __restrict__ F0,
    const half* __restrict__ F1,
    const float* __restrict__ Flow,
    const half* __restrict__ WinPos,
    const int32_t* __restrict__ Map,
    half* __restrict__ Out,
    int H, int W, FastDiv fd_w, int L, int win_len, FastDiv fd_win,
    float inv_wm1, float inv_hm1,
    int64_t s1, int64_t s2, int64_t s3
) {
    int tid = threadIdx.x;
    int tok_in_cta = tid >> 4;
    int c8 = tid & 15;
    int i = blockIdx.x * 8 + tok_in_cta;
    int stream = blockIdx.y;
    if (i >= L) return;

    const half* src = (stream == 0) ? F1 : F0;
    uint32_t ras = static_cast<uint32_t>(Map[i]);
    uint32_t y = fast_div_u32(ras, fd_w);
    uint32_t x = ras - y * static_cast<uint32_t>(W);
    uint32_t wq = fast_div_u32(static_cast<uint32_t>(i), fd_win);
    uint32_t win_i = static_cast<uint32_t>(i) - wq * static_cast<uint32_t>(win_len);

    const float* fl = Flow + static_cast<int64_t>(stream * 2) * L + ras;
    float fx = fl[0];
    float fy = fl[L];

    float wm1 = static_cast<float>(W - 1);
    float hm1 = static_cast<float>(H - 1);
    float gx = ((static_cast<float>(x) + fx) * 2.0f) * inv_wm1 - 1.0f;
    float gy = ((static_cast<float>(y) + fy) * 2.0f) * inv_hm1 - 1.0f;
    float xx = (gx + 1.0f) * 0.5f * wm1;
    float yy = (gy + 1.0f) * 0.5f * hm1;
    int x0 = static_cast<int>(floorf(xx));
    int y0 = static_cast<int>(floorf(yy));
    float left = static_cast<float>(x0 + 1) - xx;
    float right = xx - static_cast<float>(x0);
    float top = static_cast<float>(y0 + 1) - yy;
    float bottom = yy - static_cast<float>(y0);

    float w00 = left * top;
    float w01 = right * top;
    float w10 = left * bottom;
    float w11 = right * bottom;

    auto read8 = [&](int ry, int rx) -> uint4 {
        uint4 z = {0u, 0u, 0u, 0u};
        if (ry < 0 || ry >= H || rx < 0 || rx >= W) return z;
        if constexpr (HWC) {
            return reinterpret_cast<const uint4*>(src + static_cast<int64_t>(ry) * s2 + static_cast<int64_t>(rx) * s3)[c8];
        } else {
            half tmp[8];
            const half* base = src + static_cast<int64_t>(ry) * s2 + static_cast<int64_t>(rx) * s3 + (c8 * 8) * s1;
#pragma unroll
            for (int k = 0; k < 8; ++k) tmp[k] = base[k * s1];
            return *reinterpret_cast<const uint4*>(tmp);
        }
    };

    uint4 v00 = read8(y0, x0);
    uint4 v01 = read8(y0, x0 + 1);
    uint4 v10 = read8(y0 + 1, x0);
    uint4 v11 = read8(y0 + 1, x0 + 1);
    uint4 pos_v = reinterpret_cast<const uint4*>(WinPos + win_i * 128)[c8];

    const __half2* h00 = reinterpret_cast<const __half2*>(&v00);
    const __half2* h01 = reinterpret_cast<const __half2*>(&v01);
    const __half2* h10 = reinterpret_cast<const __half2*>(&v10);
    const __half2* h11 = reinterpret_cast<const __half2*>(&v11);
    const __half2* ph = reinterpret_cast<const __half2*>(&pos_v);
    uint4 out_v;
    __half2* oh = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f00 = __half22float2(h00[k]);
        float2 f01 = __half22float2(h01[k]);
        float2 f10 = __half22float2(h10[k]);
        float2 f11 = __half22float2(h11[k]);
        float rx0 = __fmaf_rn(f11.x, w11, __fmaf_rn(f10.x, w10, __fmaf_rn(f01.x, w01, f00.x * w00)));
        float rx1 = __fmaf_rn(f11.y, w11, __fmaf_rn(f10.y, w10, __fmaf_rn(f01.y, w01, f00.y * w00)));
        oh[k] = __hadd2(__floats2half2_rn(rx0, rx1), ph[k]);
    }
    reinterpret_cast<uint4*>(Out + (static_cast<int64_t>(stream) * L + i) * 128)[c8] = out_v;
}

// ============================================================================
// M5c: SM89 Fine Local Correlation R=4 (QH=4, QW=16, 4 warps, 18 KB SMEM)
// ============================================================================
__global__ void __launch_bounds__(128, 4)
kernel_local_corr_r4(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    float* __restrict__ Out,
    int H, int W
) {
    __shared__ alignas(128) half smem[3][24 * 128];

    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int b = blockIdx.z;
    int x0 = tx * 16;
    int y0 = ty * 4;
    if (x0 >= W || y0 >= H) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    const half* q_batch = Q + static_cast<int64_t>(b) * H * W * 128;
    const half* k_batch = K + static_cast<int64_t>(b) * H * W * 128;
    uint32_t q_smem = smem_u32(smem);

    {
        int r_sub = tid >> 4;
        int c = tid & 15;
        int c_swz = c ^ (r_sub & 7);
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            int p = it * 8 + r_sub;
            int py = y0 + (p >> 4);
            int px = x0 + (p & 15);
            bool v = (py < H) && (px < W);
            cp_async_ca_16_pred(
                q_smem + static_cast<uint32_t>((p * 16 + c_swz) * 16),
                v ? (q_batch + (static_cast<int64_t>(py) * W + px) * 128 + c * 8) : q_batch,
                v
            );
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    uint32_t q_reg[8][4];
    load_a_from_smem_128(q_reg, q_smem, warp_id, lane);
    __syncthreads();

    auto load_k_row = [&](int slot, int ky_local) {
        int ky = y0 - 4 + ky_local;
        uint32_t dst = smem_u32(smem[slot]);
        int p_sub = tid >> 4;
        int c = tid & 15;
        int c_swz = c ^ (p_sub & 7);
        bool y_ok = (ky >= 0 && ky < H);
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            int p = it * 8 + p_sub;
            int kx = x0 - 4 + p;
            bool v = y_ok && (kx >= 0 && kx < W);
            cp_async_ca_16_pred(
                dst + static_cast<uint32_t>((p * 16 + c_swz) * 16),
                v ? (k_batch + (static_cast<int64_t>(ky) * W + kx) * 128 + c * 8) : k_batch,
                v
            );
        }
        cp_async_commit();
    };

    load_k_row(0, 0);
    load_k_row(1, 1);

    float m0 = neg_inf(), m1 = neg_inf();
    float d0 = 0.0f, d1 = 0.0f;
    float ax0 = 0.0f, ax1 = 0.0f;
    float ay0 = 0.0f, ay1 = 0.0f;
    float ninf = neg_inf();
    int y = y0 + warp_id;

    int cur = 0;
    int pf_slot = 2;
    for (int ky_local = 0; ky_local < 12; ++ky_local) {
        if (ky_local + 2 < 12) {
            load_k_row(pf_slot, ky_local + 2);
            cp_async_wait<2>();
        } else if (ky_local + 1 < 12) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int ky = y0 - 4 + ky_local;
        int dy = ky - y;
        if (__all_sync(0xffffffff, dy >= -4 && dy <= 4 && ky >= 0 && ky < H && y < H)) {
            float s_reg[3][4];
            gemm_16x24_k128_areg(s_reg, q_reg, smem_u32(smem[cur]), lane);

            float tm0 = ninf, tm1 = ninf;
            int qx0 = g, qx1 = g + 8;
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                int p0 = n * 8 + 2 * t;
                int p1 = p0 + 1;
                int kx0 = x0 - 4 + p0, kx1 = x0 - 4 + p1;
                int dx00 = p0 - 4 - qx0, dx01 = p1 - 4 - qx0;
                int dx10 = p0 - 4 - qx1, dx11 = p1 - 4 - qx1;
                bool ok00 = (dx00 >= -4 && dx00 <= 4 && kx0 >= 0 && kx0 < W);
                bool ok01 = (dx01 >= -4 && dx01 <= 4 && kx1 >= 0 && kx1 < W);
                bool ok10 = (dx10 >= -4 && dx10 <= 4 && kx0 >= 0 && kx0 < W);
                bool ok11 = (dx11 >= -4 && dx11 <= 4 && kx1 >= 0 && kx1 < W);
                if (!ok00) s_reg[n][0] = ninf;
                if (!ok01) s_reg[n][1] = ninf;
                if (!ok10) s_reg[n][2] = ninf;
                if (!ok11) s_reg[n][3] = ninf;
                tm0 = fmaxf(tm0, fmaxf(s_reg[n][0], s_reg[n][1]));
                tm1 = fmaxf(tm1, fmaxf(s_reg[n][2], s_reg[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 2));

            float m0_new = fmaxf(m0, tm0);
            float m1_new = fmaxf(m1, tm1);
            float a0 = (d0 > 0.0f) ? exp2_approx((m0 - m0_new) * SCALE_LOG2) : 0.0f;
            float a1 = (d1 > 0.0f) ? exp2_approx((m1 - m1_new) * SCALE_LOG2) : 0.0f;
            d0 *= a0; ax0 *= a0; ay0 *= a0;
            d1 *= a1; ax1 *= a1; ay1 *= a1;
            m0 = m0_new; m1 = m1_new;

            float nms0 = -m0 * SCALE_LOG2;
            float nms1 = -m1 * SCALE_LOG2;
            float rd0 = 0.0f, rd1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                int p0 = n * 8 + 2 * t;
                int p1 = p0 + 1;
                float fdx00 = static_cast<float>(p0 - 4 - qx0);
                float fdx01 = static_cast<float>(p1 - 4 - qx0);
                float fdx10 = static_cast<float>(p0 - 4 - qx1);
                float fdx11 = static_cast<float>(p1 - 4 - qx1);
                float e00 = exp2_approx(__fmaf_rn(s_reg[n][0], SCALE_LOG2, nms0));
                float e01 = exp2_approx(__fmaf_rn(s_reg[n][1], SCALE_LOG2, nms0));
                float e10 = exp2_approx(__fmaf_rn(s_reg[n][2], SCALE_LOG2, nms1));
                float e11 = exp2_approx(__fmaf_rn(s_reg[n][3], SCALE_LOG2, nms1));
                rd0 += e00 + e01;
                ax0 = __fmaf_rn(e00, fdx00, __fmaf_rn(e01, fdx01, ax0));
                rd1 += e10 + e11;
                ax1 = __fmaf_rn(e10, fdx10, __fmaf_rn(e11, fdx11, ax1));
            }
            d0 += rd0;
            ay0 = __fmaf_rn(rd0, static_cast<float>(dy), ay0);
            d1 += rd1;
            ay1 = __fmaf_rn(rd1, static_cast<float>(dy), ay1);
        }
        __syncthreads();
        cur = (cur == 2) ? 0 : (cur + 1);
        pf_slot = (pf_slot == 2) ? 0 : (pf_slot + 1);
    }

    if (__any_sync(0xffffffff, y >= H)) return;
    d0  += __shfl_xor_sync(0xffffffff, d0,  1);
    ax0 += __shfl_xor_sync(0xffffffff, ax0, 1);
    ay0 += __shfl_xor_sync(0xffffffff, ay0, 1);
    d1  += __shfl_xor_sync(0xffffffff, d1,  1);
    ax1 += __shfl_xor_sync(0xffffffff, ax1, 1);
    ay1 += __shfl_xor_sync(0xffffffff, ay1, 1);
    d0  += __shfl_xor_sync(0xffffffff, d0,  2);
    ax0 += __shfl_xor_sync(0xffffffff, ax0, 2);
    ay0 += __shfl_xor_sync(0xffffffff, ay0, 2);
    d1  += __shfl_xor_sync(0xffffffff, d1,  2);
    ax1 += __shfl_xor_sync(0xffffffff, ax1, 2);
    ay1 += __shfl_xor_sync(0xffffffff, ay1, 2);

    if (t == 0) {
        int L = H * W;
        float* ox_ptr = Out + (static_cast<int64_t>(b * 2) * H + y) * W;
        float* oy_ptr = ox_ptr + L;
        int x_a = x0 + g;
        int x_b = x0 + g + 8;
        if (x_a < W) {
            float inv0 = rcp_nr(d0);
            ox_ptr[x_a] = ax0 * inv0;
            oy_ptr[x_a] = ay0 * inv0;
        }
        if (x_b < W) {
            float inv1 = rcp_nr(d1);
            ox_ptr[x_b] = ax1 * inv1;
            oy_ptr[x_b] = ay1 * inv1;
        }
    }
}

// ============================================================================
// M5d: SM89 Fine Local Flow Propagation R=1 (QH=8, QW=16, 8 warps, 32 KB SMEM)
// ============================================================================
template <bool WRITE_PACKED>
__global__ void __launch_bounds__(256, 2)
kernel_local_prop_r1(
    const half* __restrict__ Source,
    const float* __restrict__ Fine,
    const float* __restrict__ Coarse,
    const half* __restrict__ W_qkt_T,
    const half* __restrict__ BiasQK,
    const float* __restrict__ WeightBK,
    const float* __restrict__ ConstBK,
    float* __restrict__ Out,
    half* __restrict__ Packed,
    int H, int W, int pad_c
) {
    __shared__ alignas(128) half smem[2][8192];

    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int b = blockIdx.z;
    int x0 = tx * 16;
    int y0 = ty * 8;
    if (x0 >= W || y0 >= H) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    const half* src_batch = Source + static_cast<int64_t>(b) * H * W * 128;
    uint32_t buf0 = smem_u32(smem[0]);
    uint32_t buf1 = smem_u32(smem[1]);

    {
        int r_sub = tid >> 4;
        int c = tid & 15;
        int c_swz = c ^ (r_sub & 7);
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            int p = it * 16 + r_sub;
            int py = y0 + (p >> 4);
            int px = x0 + (p & 15);
            bool v = (py < H) && (px < W);
            cp_async_ca_16_pred(
                buf0 + static_cast<uint32_t>((p * 16 + c_swz) * 16),
                v ? (src_batch + (static_cast<int64_t>(py) * W + px) * 128 + c * 8) : src_batch,
                v
            );
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    uint32_t src_reg[8][4];
    load_a_from_smem_128(src_reg, buf0, warp_id, lane);
    __syncthreads();

    cp_load_mat64x128<256, true>(buf0, W_qkt_T, tid);
    cp_load_mat64x128<256, true>(buf1, W_qkt_T + 64 * 128, tid);
    cp_async_commit();

    float bias0 = 0.0f, bias1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int col_a = 16 * k + 2 * t;
        int col_b = col_a + 8;
        float w0 = WeightBK[col_a], w1 = WeightBK[col_a + 1];
        float w2 = WeightBK[col_b], w3 = WeightBK[col_b + 1];
        float2 f0 = unpack_half2(src_reg[k][0]);
        float2 f1 = unpack_half2(src_reg[k][1]);
        float2 f2 = unpack_half2(src_reg[k][2]);
        float2 f3 = unpack_half2(src_reg[k][3]);
        bias0 = __fmaf_rn(f0.x, w0, __fmaf_rn(f0.y, w1, __fmaf_rn(f2.x, w2, __fmaf_rn(f2.y, w3, bias0))));
        bias1 = __fmaf_rn(f1.x, w0, __fmaf_rn(f1.y, w1, __fmaf_rn(f3.x, w2, __fmaf_rn(f3.y, w3, bias1))));
    }
    bias0 += __shfl_xor_sync(0xffffffff, bias0, 1);
    bias0 += __shfl_xor_sync(0xffffffff, bias0, 2);
    bias1 += __shfl_xor_sync(0xffffffff, bias1, 1);
    bias1 += __shfl_xor_sync(0xffffffff, bias1, 2);
    float cbk = ConstBK[0];
    bias0 += cbk;
    bias1 += cbk;

    cp_async_wait<0>();
    __syncthreads();

    float q_acc[16][4];
    gemm_16xN_k128_areg<8, true>(q_acc, src_reg, buf0, lane);
    gemm_16xN_k128_areg<8, true>(q_acc + 8, src_reg, buf1, lane);

    const __half2* bqk2 = reinterpret_cast<const __half2*>(BiasQK);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c0 = 2 * k, c1 = 2 * k + 1;
        float2 b0 = __half22float2(bqk2[c0 * 4 + t]);
        float2 b1 = __half22float2(bqk2[c1 * 4 + t]);
        src_reg[k][0] = pack_half2(q_acc[c0][0] + b0.x, q_acc[c0][1] + b0.y);
        src_reg[k][1] = pack_half2(q_acc[c0][2] + b0.x, q_acc[c0][3] + b0.y);
        src_reg[k][2] = pack_half2(q_acc[c1][0] + b1.x, q_acc[c1][1] + b1.y);
        src_reg[k][3] = pack_half2(q_acc[c1][2] + b1.x, q_acc[c1][3] + b1.y);
    }
    __syncthreads();

    half* sm_raw = reinterpret_cast<half*>(smem);
    float* sm_fx = reinterpret_cast<float*>(sm_raw + 10240);
    float* sm_fy = sm_fx + 128;

    int L = H * W;
    const float* fx_fine = Fine + static_cast<int64_t>(b * 2) * L;
    const float* fy_fine = fx_fine + L;
    const float* fx_coarse = Coarse + static_cast<int64_t>(b * 2) * L;
    const float* fy_coarse = fx_coarse + L;

    auto load_halo_row = [&](int slot, int ky_local) {
        int ky = y0 - 1 + ky_local;
        uint32_t dst_k = smem_u32(sm_raw + slot * (24 * 128));
        bool y_ok = (ky >= 0 && ky < H);
        {
            int p = tid >> 4;
            int c = tid & 15;
            int c_swz = c ^ (p & 7);
            int kx = x0 - 1 + p;
            bool v = y_ok && (kx >= 0 && kx < W);
            cp_async_ca_16_pred(
                dst_k + static_cast<uint32_t>((p * 16 + c_swz) * 16),
                v ? (src_batch + (static_cast<int64_t>(ky) * W + kx) * 128 + c * 8) : src_batch,
                v
            );
        }
        if (tid < 128) {
            int p = 16 + (tid >> 4);
            int c = tid & 15;
            int c_swz = c ^ (p & 7);
            int kx = x0 - 1 + p;
            bool v = y_ok && (p < 18) && (kx >= 0 && kx < W);
            cp_async_ca_16_pred(
                dst_k + static_cast<uint32_t>((p * 16 + c_swz) * 16),
                v ? (src_batch + (static_cast<int64_t>(ky) * W + kx) * 128 + c * 8) : src_batch,
                v
            );
        }
        cp_async_commit();
        if (tid < 24) {
            int kx = x0 - 1 + tid;
            bool v = y_ok && (tid < 18) && (kx >= 0 && kx < W);
            int off = ky * W + kx;
            sm_fx[slot * 24 + tid] = v ? (fx_fine[off] + fx_coarse[off]) : 0.0f;
            sm_fy[slot * 24 + tid] = v ? (fy_fine[off] + fy_coarse[off]) : 0.0f;
        }
    };

    load_halo_row(0, 0);
    load_halo_row(1, 1);

    float m0 = neg_inf(), m1 = neg_inf();
    float d0 = 0.0f, d1 = 0.0f;
    float ax0 = 0.0f, ax1 = 0.0f;
    float ay0 = 0.0f, ay1 = 0.0f;
    float ninf = neg_inf();
    int y = y0 + warp_id;

    int cur = 0;
    int pf_slot = 2;
    for (int ky_local = 0; ky_local < 10; ++ky_local) {
        if (ky_local + 2 < 10) {
            load_halo_row(pf_slot, ky_local + 2);
            cp_async_wait<2>();
        } else if (ky_local + 1 < 10) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int ky = y0 - 1 + ky_local;
        int dy = ky - y;
        if (dy >= -1 && dy <= 1 && y < H) {
            float s_reg[3][4];
            gemm_16x24_k128_areg(s_reg, src_reg, smem_u32(sm_raw + cur * (24 * 128)), lane);

            bool y_in = (ky >= 0 && ky < H);
            int qx0 = g, qx1 = g + 8;
            float tm0 = ninf, tm1 = ninf;
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                int p0 = n * 8 + 2 * t;
                int p1 = p0 + 1;
                int kx0 = x0 - 1 + p0, kx1 = x0 - 1 + p1;
                bool in0 = y_in && (p0 < 18) && (kx0 >= 0 && kx0 < W);
                bool in1 = y_in && (p1 < 18) && (kx1 >= 0 && kx1 < W);
                int dx00 = p0 - 1 - qx0, dx01 = p1 - 1 - qx0;
                int dx10 = p0 - 1 - qx1, dx11 = p1 - 1 - qx1;
                s_reg[n][0] = (dx00 >= -1 && dx00 <= 1) ? (s_reg[n][0] + (in0 ? bias0 : 0.0f)) : ninf;
                s_reg[n][1] = (dx01 >= -1 && dx01 <= 1) ? (s_reg[n][1] + (in1 ? bias0 : 0.0f)) : ninf;
                s_reg[n][2] = (dx10 >= -1 && dx10 <= 1) ? (s_reg[n][2] + (in0 ? bias1 : 0.0f)) : ninf;
                s_reg[n][3] = (dx11 >= -1 && dx11 <= 1) ? (s_reg[n][3] + (in1 ? bias1 : 0.0f)) : ninf;
                tm0 = fmaxf(tm0, fmaxf(s_reg[n][0], s_reg[n][1]));
                tm1 = fmaxf(tm1, fmaxf(s_reg[n][2], s_reg[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 2));

            float m0_new = fmaxf(m0, tm0);
            float m1_new = fmaxf(m1, tm1);
            float a0 = (d0 > 0.0f) ? exp2_approx((m0 - m0_new) * SCALE_LOG2) : 0.0f;
            float a1 = (d1 > 0.0f) ? exp2_approx((m1 - m1_new) * SCALE_LOG2) : 0.0f;
            d0 *= a0; ax0 *= a0; ay0 *= a0;
            d1 *= a1; ax1 *= a1; ay1 *= a1;
            m0 = m0_new; m1 = m1_new;

            float nms0 = -m0 * SCALE_LOG2;
            float nms1 = -m1 * SCALE_LOG2;
            const float* fxs = sm_fx + cur * 24;
            const float* fys = sm_fy + cur * 24;
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                int p0 = n * 8 + 2 * t;
                int p1 = p0 + 1;
                float vx0 = fxs[p0], vy0 = fys[p0];
                float vx1 = fxs[p1], vy1 = fys[p1];
                float e00 = exp2_approx(__fmaf_rn(s_reg[n][0], SCALE_LOG2, nms0));
                float e01 = exp2_approx(__fmaf_rn(s_reg[n][1], SCALE_LOG2, nms0));
                float e10 = exp2_approx(__fmaf_rn(s_reg[n][2], SCALE_LOG2, nms1));
                float e11 = exp2_approx(__fmaf_rn(s_reg[n][3], SCALE_LOG2, nms1));
                d0 += e00 + e01;
                ax0 = __fmaf_rn(e00, vx0, __fmaf_rn(e01, vx1, ax0));
                ay0 = __fmaf_rn(e00, vy0, __fmaf_rn(e01, vy1, ay0));
                d1 += e10 + e11;
                ax1 = __fmaf_rn(e10, vx0, __fmaf_rn(e11, vx1, ax1));
                ay1 = __fmaf_rn(e10, vy0, __fmaf_rn(e11, vy1, ay1));
            }
        }
        __syncthreads();
        cur = (cur == 2) ? 0 : (cur + 1);
        pf_slot = (pf_slot == 2) ? 0 : (pf_slot + 1);
    }

    if (__any_sync(0xffffffff, y >= H)) return;
    d0  += __shfl_xor_sync(0xffffffff, d0,  1);
    ax0 += __shfl_xor_sync(0xffffffff, ax0, 1);
    ay0 += __shfl_xor_sync(0xffffffff, ay0, 1);
    d1  += __shfl_xor_sync(0xffffffff, d1,  1);
    ax1 += __shfl_xor_sync(0xffffffff, ax1, 1);
    ay1 += __shfl_xor_sync(0xffffffff, ay1, 1);
    d0  += __shfl_xor_sync(0xffffffff, d0,  2);
    ax0 += __shfl_xor_sync(0xffffffff, ax0, 2);
    ay0 += __shfl_xor_sync(0xffffffff, ay0, 2);
    d1  += __shfl_xor_sync(0xffffffff, d1,  2);
    ax1 += __shfl_xor_sync(0xffffffff, ax1, 2);
    ay1 += __shfl_xor_sync(0xffffffff, ay1, 2);

    float ox0 = ax0 * rcp_nr(d0), oy0 = ay0 * rcp_nr(d0);
    float ox1 = ax1 * rcp_nr(d1), oy1 = ay1 * rcp_nr(d1);

    if (t == 0) {
        float* ox_ptr = Out + (static_cast<int64_t>(b * 2) * H + y) * W;
        float* oy_ptr = ox_ptr + L;
        int xa = x0 + g, xb = x0 + g + 8;
        if (xa < W) { ox_ptr[xa] = ox0; oy_ptr[xa] = oy0; }
        if (xb < W) { ox_ptr[xb] = ox1; oy_ptr[xb] = oy1; }
    }

    if constexpr (WRITE_PACKED) {
        half* pack_row = Packed + (static_cast<int64_t>(b) * H + y) * W * pad_c;
        const half* src_row = src_batch + static_cast<int64_t>(y) * W * 128;
        if (t == 0) {
            int xa = x0 + g, xb = x0 + g + 8;
            if (xa < W) {
                pack_row[xa * pad_c + 0] = __float2half_rn(ox0);
                pack_row[xa * pad_c + 1] = __float2half_rn(oy0);
                for (int p = 130; p < pad_c; ++p) pack_row[xa * pad_c + p] = __float2half(0.0f);
            }
            if (xb < W) {
                pack_row[xb * pad_c + 0] = __float2half_rn(ox1);
                pack_row[xb * pad_c + 1] = __float2half_rn(oy1);
                for (int p = 130; p < pad_c; ++p) pack_row[xb * pad_c + p] = __float2half(0.0f);
            }
        }
        for (int p = 0; p < 16; ++p) {
            int x = x0 + p;
            if (x < W) {
                const uint32_t* sr = reinterpret_cast<const uint32_t*>(src_row + x * 128);
                uint32_t* ds = reinterpret_cast<uint32_t*>(pack_row + x * pad_c + 2);
                ds[lane] = sr[lane];
                ds[lane + 32] = sr[lane + 32];
            }
        }
    }
}

// ============================================================================
// M4 V4: Zero-TRT SM89 Mask Conv3x3(130->256)+ReLU Direct-LDG.E.128 (0 weight SMEM! 0 tap barriers! 81KB L1!)
// ============================================================================
template <bool TWO_PTR>
__global__ void __launch_bounds__(256, 2)
kernel_mask_conv3x3_direct(
    const float* __restrict__ Flow,
    const half* __restrict__ Source,
    const half* __restrict__ Packed,
    const uint4* __restrict__ W_feat_ldg, // [2 (ci64), 4 (co64), 9 (tap), 4 (k16), 4 (n16), 32 (lane)]
    const half* __restrict__ W_flow,
    const float* __restrict__ Bias,
    half* __restrict__ Mid,
    int H, int W, int in_c
) {
    // ONLY 23.5 KB SMEM -> 2 CTAs/SM = 47 KB SMEM + 81 KB L1 cache (holds ALL 72 KB of 9-tap weights!)
    __shared__ alignas(128) half smem_x[184 * 64];

    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int bz = blockIdx.z;
    int co_blk = bz & 3;
    int b = bz >> 2;
    int x0 = tx * 16;
    int y0 = ty * 8;
    if (x0 >= W || y0 >= H) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    float acc[8][4];
    int co_base = co_blk * 64;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        float b_lo = Bias[co_base + n * 8 + 2 * t];
        float b_hi = Bias[co_base + n * 8 + 2 * t + 1];
        acc[n][0] = b_lo; acc[n][1] = b_hi;
        acc[n][2] = b_lo; acc[n][3] = b_hi;
    }

    uint32_t sx_base = smem_u32(smem_x);
    const half* src_batch = TWO_PTR ? (Source + static_cast<int64_t>(b) * H * W * 128)
                                    : (Packed + static_cast<int64_t>(b) * H * W * in_c);

    auto load_halo_64 = [&](int ci_blk) {
        int ci_off = TWO_PTR ? (ci_blk * 64) : (2 + ci_blk * 64);
        [[maybe_unused]] int pix_stride = TWO_PTR ? 128 : in_c;
        for (int idx = tid; idx < 180 * 8; idx += 256) {
            int p = idx >> 3;
            int c = idx & 7;
            int hy = p / 18;
            int hx = p - hy * 18;
            int py = y0 - 1 + hy;
            int px = x0 - 1 + hx;
            bool v = (py >= 0 && py < H && px >= 0 && px < W);
            int c_swz = c ^ (p & 7);
            if constexpr (TWO_PTR) {
                cp_async_ca_16_pred(
                    sx_base + static_cast<uint32_t>((p * 8 + c_swz) * 16),
                    v ? (src_batch + (static_cast<int64_t>(py) * W + px) * 128 + ci_off + c * 8) : src_batch,
                    v
                );
            } else {
                uint4 val = {0u, 0u, 0u, 0u};
                if (v) {
                    const half* gp = src_batch + (static_cast<int64_t>(py) * W + px) * pix_stride + ci_off + c * 8;
                    uint32_t* dst_v = reinterpret_cast<uint32_t*>(&val);
                    const uint32_t* gp32 = reinterpret_cast<const uint32_t*>(gp);
                    dst_v[0] = gp32[0]; dst_v[1] = gp32[1]; dst_v[2] = gp32[2]; dst_v[3] = gp32[3];
                }
                reinterpret_cast<uint4*>(smem_x)[p * 8 + c_swz] = val;
            }
        }
        if constexpr (TWO_PTR) cp_async_commit();
    };

    for (int ci_blk = 0; ci_blk < 2; ++ci_blk) {
        load_halo_64(ci_blk);
        if constexpr (TWO_PTR) cp_async_wait<0>();
        __syncthreads();

        const uint4* w_ci_co = W_feat_ldg + static_cast<int64_t>(ci_blk * 4 + co_blk) * (9 * 4 * 4 * 32) + lane;
        // ALL 9 taps continuously pipelined with PREF=4 (144 % 4 == 0, ZERO tap stalls, ZERO barriers, 81KB L1!)
        uint4 wbuf[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) wbuf[p] = ldg_nc_u4(w_ci_co + p * 32);
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            int dy = tap / 3;
            int dx = tap - dy * 3;
            int p_lane = (warp_id + dy) * 18 + dx + (lane & 15);
            uint32_t a_c0 = static_cast<uint32_t>((lane >> 4) ^ (p_lane & 7));
            uint32_t a_row_addr = sx_base + static_cast<uint32_t>(p_lane) * 128u;
            uint32_t ac[4], an[4];
            ldmatrix_x4(ac[0], ac[1], ac[2], ac[3], a_row_addr + a_c0 * 16u);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < 3) {
                    ldmatrix_x4(an[0], an[1], an[2], an[3], a_row_addr + (static_cast<uint32_t>(2 * (k + 1)) ^ a_c0) * 16u);
                }
#pragma unroll
                for (int n2 = 0; n2 < 4; ++n2) {
                    int s = tap * 16 + k * 4 + n2;
                    uint4 bc = wbuf[s & 3];
                    if (s + 4 < 144) wbuf[s & 3] = ldg_nc_u4(w_ci_co + (s + 4) * 32);
                    mma_m16n8k16_f32(acc[2 * n2][0], acc[2 * n2][1], acc[2 * n2][2], acc[2 * n2][3], ac[0], ac[1], ac[2], ac[3], bc.x, bc.y);
                    mma_m16n8k16_f32(acc[2 * n2 + 1][0], acc[2 * n2 + 1][1], acc[2 * n2 + 1][2], acc[2 * n2 + 1][3], ac[0], ac[1], ac[2], ac[3], bc.z, bc.w);
                }
                if (k < 3) {
                    ac[0] = an[0]; ac[1] = an[1]; ac[2] = an[2]; ac[3] = an[3];
                }
            }
        }
        __syncthreads();
    }

    float* sm_fl = reinterpret_cast<float*>(smem_x);
    if (tid < 180) {
        int hy = tid / 18;
        int hx = tid - hy * 18;
        int py = y0 - 1 + hy;
        int px = x0 - 1 + hx;
        bool v = (py >= 0 && py < H && px >= 0 && px < W);
        if constexpr (TWO_PTR) {
            int L = H * W;
            const float* fx_b = Flow + static_cast<int64_t>(b * 2) * L;
            const float* fy_b = fx_b + L;
            sm_fl[tid * 2 + 0] = v ? __half2float(__float2half_rn(fx_b[py * W + px])) : 0.0f;
            sm_fl[tid * 2 + 1] = v ? __half2float(__float2half_rn(fy_b[py * W + px])) : 0.0f;
        } else {
            const half* gp = src_batch + (static_cast<int64_t>(py) * W + px) * in_c;
            sm_fl[tid * 2 + 0] = v ? __half2float(gp[0]) : 0.0f;
            sm_fl[tid * 2 + 1] = v ? __half2float(gp[1]) : 0.0f;
        }
    }
    __syncthreads();

    const half* wf_blk = W_flow + co_blk * (9 * 64 * 2);
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        int dy = tap / 3;
        int dx = tap - dy * 3;
        int p0 = (warp_id + dy) * 18 + dx + g;
        int p1 = p0 + 8;
        float f0x = sm_fl[p0 * 2 + 0], f0y = sm_fl[p0 * 2 + 1];
        float f1x = sm_fl[p1 * 2 + 0], f1y = sm_fl[p1 * 2 + 1];
        const __half2* wtap = reinterpret_cast<const __half2*>(wf_blk + tap * (64 * 2));
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            float2 w_lo = __half22float2(wtap[n * 8 + 2 * t]);
            float2 w_hi = __half22float2(wtap[n * 8 + 2 * t + 1]);
            acc[n][0] = __fmaf_rn(f0x, w_lo.x, __fmaf_rn(f0y, w_lo.y, acc[n][0]));
            acc[n][1] = __fmaf_rn(f0x, w_hi.x, __fmaf_rn(f0y, w_hi.y, acc[n][1]));
            acc[n][2] = __fmaf_rn(f1x, w_lo.x, __fmaf_rn(f1y, w_lo.y, acc[n][2]));
            acc[n][3] = __fmaf_rn(f1x, w_hi.x, __fmaf_rn(f1y, w_hi.y, acc[n][3]));
        }
    }

    __syncthreads();
    // Reuse 23.5 KB smem_x for 16 KB output transpose (128 pixels x 64 ch)!
    uint32_t* out_s = reinterpret_cast<uint32_t*>(smem_x);
    int r0 = warp_id * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        int c_swz = n ^ g;
        out_s[(r0 * 8 + c_swz) * 4 + t] = pack_half2(fmaxf(acc[n][0], 0.0f), fmaxf(acc[n][1], 0.0f));
        out_s[(r1 * 8 + c_swz) * 4 + t] = pack_half2(fmaxf(acc[n][2], 0.0f), fmaxf(acc[n][3], 0.0f));
    }
    __syncthreads();

    half* mid_batch = Mid + static_cast<int64_t>(b) * H * W * 256;
    const uint4* s_u4 = reinterpret_cast<const uint4*>(smem_x);
    int p_sub = tid >> 3;
    int c = tid & 7;
    int c_swz = c ^ (p_sub & 7);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        int p = it * 32 + p_sub;
        int py = y0 + (p >> 4);
        int px = x0 + (p & 15);
        if (py < H && px < W) {
            reinterpret_cast<uint4*>(mid_batch + (static_cast<int64_t>(py) * W + px) * 256 + co_base)[c] = s_u4[p * 8 + c_swz];
        }
    }
}

// ============================================================================
// M4 Layer 2: Fused Conv1x1(256->144) + 4x Convex Upsampler V2 (Fixed sync + prefetch)
// ============================================================================
template <bool FUSE_CONVEX>
__global__ void __launch_bounds__(128, FUSE_CONVEX ? 3 : 2)
kernel_mask_conv1x1(
    const half* __restrict__ Mid,
    const half* __restrict__ W_1x1_pack,
    const float* __restrict__ Bias_1x1,
    const float* __restrict__ Flow,
    half* __restrict__ Out,
    int H, int W, FastDiv fd_w
) {
    __shared__ alignas(128) half smem_a[2][64 * 32];
    __shared__ alignas(128) half smem_w[2][144 * 32];

    int L = H * W;
    int row0 = blockIdx.x * 64;
    int b = blockIdx.y;
    int valid_rows = min(64, L - row0);
    if (valid_rows <= 0) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    float acc[18][4];
#pragma unroll
    for (int c = 0; c < 18; ++c) {
        float b_lo = Bias_1x1[c * 8 + 2 * t];
        float b_hi = Bias_1x1[c * 8 + 2 * t + 1];
        acc[c][0] = b_lo; acc[c][1] = b_hi;
        acc[c][2] = b_lo; acc[c][3] = b_hi;
    }

    const half* mid_batch = Mid + static_cast<int64_t>(b) * L * 256;

    auto load_stage = [&](int stage, int ks) {
        uint32_t sa = smem_u32(smem_a[stage]);
        uint32_t sw = smem_u32(smem_w[stage]);
        int ra = tid >> 2;
        int ca = tid & 3;
        int ca_swz = ca ^ ((ra >> 1) & 3);
        bool va0 = ra < valid_rows;
        bool va1 = (ra + 32) < valid_rows;
        cp_async_cg_16_pred(sa + static_cast<uint32_t>((ra * 4 + ca_swz) * 16), va0 ? (mid_batch + static_cast<int64_t>(row0 + ra) * 256 + ks * 32 + ca * 8) : mid_batch, va0);
        cp_async_cg_16_pred(sa + static_cast<uint32_t>(((ra + 32) * 4 + ca_swz) * 16), va1 ? (mid_batch + static_cast<int64_t>(row0 + ra + 32) * 256 + ks * 32 + ca * 8) : mid_batch, va1);

        const half* wp = W_1x1_pack + ks * (144 * 32);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int rw = it * 32 + ra;
            cp_async_cg_16(sw + static_cast<uint32_t>((rw * 4 + ca_swz) * 16), wp + rw * 32 + ca * 8);
        }
        if (tid < 64) {
            int rw = 128 + ra;
            cp_async_cg_16(sw + static_cast<uint32_t>((rw * 4 + ca_swz) * 16), wp + rw * 32 + ca * 8);
        }
        cp_async_commit();
    };

    load_stage(0, 0);

    uint32_t a_lane_r = static_cast<uint32_t>(warp_id * 16 + (lane & 15));
    uint32_t a_swz_p = static_cast<uint32_t>((lane >> 1) & 3);
    uint32_t a_c_half = static_cast<uint32_t>(lane >> 4);
    uint32_t b_lane_n = static_cast<uint32_t>(((lane >> 4) << 3) | (lane & 7));
    uint32_t b_swz_p = static_cast<uint32_t>((lane & 7) >> 1);
    uint32_t b_c_half = static_cast<uint32_t>((lane >> 3) & 1);

#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int cur = ks & 1;
        int nxt = cur ^ 1;
        if (ks < 7) {
            load_stage(nxt, ks + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        uint32_t sa = smem_u32(smem_a[cur]);
        uint32_t sw = smem_u32(smem_w[cur]);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            uint32_t a_cswz = (static_cast<uint32_t>(2 * kh) | a_c_half) ^ a_swz_p;
            uint32_t b_cswz = (static_cast<uint32_t>(2 * kh) | b_c_half) ^ b_swz_p;
            uint32_t a0, a1, a2, a3, bc[4], bn[4];
            ldmatrix_x4(a0, a1, a2, a3, sa + a_lane_r * 64u + a_cswz * 16u);
            uint32_t b_addr = sw + b_lane_n * 64u + b_cswz * 16u;
            ldmatrix_x4(bc[0], bc[1], bc[2], bc[3], b_addr);
#pragma unroll
            for (int n2 = 0; n2 < 9; ++n2) {
                if (n2 + 1 < 9) ldmatrix_x4(bn[0], bn[1], bn[2], bn[3], b_addr + static_cast<uint32_t>((n2 + 1) * 16 * 64));
                mma_m16n8k16_f32(acc[2 * n2][0], acc[2 * n2][1], acc[2 * n2][2], acc[2 * n2][3], a0, a1, a2, a3, bc[0], bc[1]);
                mma_m16n8k16_f32(acc[2 * n2 + 1][0], acc[2 * n2 + 1][1], acc[2 * n2 + 1][2], acc[2 * n2 + 1][3], a0, a1, a2, a3, bc[2], bc[3]);
                bc[0] = bn[0]; bc[1] = bn[1]; bc[2] = bn[2]; bc[3] = bn[3];
            }
        }
        // CRITICAL: all warps must finish reading smem_a[cur]/smem_w[cur] before next iter overwrites cur!
        __syncthreads();
    }

    int pix0 = row0 + warp_id * 16 + g;
    int pix1 = pix0 + 8;

    if constexpr (FUSE_CONVEX) {
        const float* fx_b = Flow + static_cast<int64_t>(b * 2) * L;
        const float* fy_b = fx_b + L;
        int out_w = W * 4;
        int out_h = H * 4;
        half* out_x = Out + static_cast<int64_t>(b * 2) * out_h * out_w;
        half* out_y = out_x + static_cast<int64_t>(out_h) * out_w;
        int sy_a = t >> 1;
        int sx_pair = (t & 1) * 2;

        auto emit_pixel = [&](int pix, int half_sel) {
            if (pix >= L) return;
            uint32_t yc = fast_div_u32(static_cast<uint32_t>(pix), fd_w);
            uint32_t xc = static_cast<uint32_t>(pix) - yc * static_cast<uint32_t>(W);
            float fx9[9], fy9[9];
#pragma unroll
            for (int o = 0; o < 9; ++o) {
                int yy = static_cast<int>(yc) + (o / 3) - 1;
                int xx = static_cast<int>(xc) + (o % 3) - 1;
                bool in_f = (yy >= 0 && yy < H && xx >= 0 && xx < W);
                fx9[o] = in_f ? fx_b[yy * W + xx] : 0.0f;
                fy9[o] = in_f ? fy_b[yy * W + xx] : 0.0f;
            }
            int i0 = half_sel ? 2 : 0;
            int i1 = half_sel ? 3 : 1;

            float m_a0 = acc[0][i0], m_a1 = acc[0][i1];
            float m_b0 = acc[1][i0], m_b1 = acc[1][i1];
#pragma unroll
            for (int o = 1; o < 9; ++o) {
                m_a0 = fmaxf(m_a0, acc[2 * o][i0]);
                m_a1 = fmaxf(m_a1, acc[2 * o][i1]);
                m_b0 = fmaxf(m_b0, acc[2 * o + 1][i0]);
                m_b1 = fmaxf(m_b1, acc[2 * o + 1][i1]);
            }
            float da0 = 0.0f, xa0 = 0.0f, ya0 = 0.0f;
            float da1 = 0.0f, xa1 = 0.0f, ya1 = 0.0f;
            float db0 = 0.0f, xb0 = 0.0f, yb0 = 0.0f;
            float db1 = 0.0f, xb1 = 0.0f, yb1 = 0.0f;
#pragma unroll
            for (int o = 0; o < 9; ++o) {
                float wa0 = exp2_approx((acc[2 * o][i0] - m_a0) * LOG2E);
                float wa1 = exp2_approx((acc[2 * o][i1] - m_a1) * LOG2E);
                float wb0 = exp2_approx((acc[2 * o + 1][i0] - m_b0) * LOG2E);
                float wb1 = exp2_approx((acc[2 * o + 1][i1] - m_b1) * LOG2E);
                float fx = fx9[o], fy = fy9[o];
                da0 += wa0; xa0 = __fmaf_rn(wa0, fx, xa0); ya0 = __fmaf_rn(wa0, fy, ya0);
                da1 += wa1; xa1 = __fmaf_rn(wa1, fx, xa1); ya1 = __fmaf_rn(wa1, fy, ya1);
                db0 += wb0; xb0 = __fmaf_rn(wb0, fx, xb0); yb0 = __fmaf_rn(wb0, fy, yb0);
                db1 += wb1; xb1 = __fmaf_rn(wb1, fx, xb1); yb1 = __fmaf_rn(wb1, fy, yb1);
            }
            float ia0 = 4.0f * rcp_nr(da0), ia1 = 4.0f * rcp_nr(da1);
            float ib0 = 4.0f * rcp_nr(db0), ib1 = 4.0f * rcp_nr(db1);

            int ox_col = static_cast<int>(xc) * 4 + sx_pair;
            int oy_a = static_cast<int>(yc) * 4 + sy_a;
            int oy_b = oy_a + 2;
            *reinterpret_cast<__half2*>(out_x + oy_a * out_w + ox_col) = __floats2half2_rn(xa0 * ia0, xa1 * ia1);
            *reinterpret_cast<__half2*>(out_y + oy_a * out_w + ox_col) = __floats2half2_rn(ya0 * ia0, ya1 * ia1);
            *reinterpret_cast<__half2*>(out_x + oy_b * out_w + ox_col) = __floats2half2_rn(xb0 * ib0, xb1 * ib1);
            *reinterpret_cast<__half2*>(out_y + oy_b * out_w + ox_col) = __floats2half2_rn(yb0 * ib0, yb1 * ib1);
        };

        emit_pixel(pix0, 0);
        emit_pixel(pix1, 1);
    } else {
        half* out_b = Out + static_cast<int64_t>(b) * L * 144;
#pragma unroll
        for (int c = 0; c < 18; ++c) {
            int ch = c * 8 + 2 * t;
            if (pix0 < L) *reinterpret_cast<__half2*>(out_b + static_cast<int64_t>(pix0) * 144 + ch) = __floats2half2_rn(acc[c][0], acc[c][1]);
            if (pix1 < L) *reinterpret_cast<__half2*>(out_b + static_cast<int64_t>(pix1) * 144 + ch) = __floats2half2_rn(acc[c][2], acc[c][3]);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
kernel_convex4x(
    const half* __restrict__ Mask,
    const float* __restrict__ Flow,
    half* __restrict__ Out,
    int H, int W,
    int64_t sm0, int64_t sm1, int64_t sm2, int64_t sm3
) {
    int tid = threadIdx.x;
    int sub = tid & 15;
    int xc = blockIdx.x * 16 + (tid >> 4);
    int yc = blockIdx.y;
    int b = blockIdx.z;
    if (xc >= W || yc >= H) return;

    int L = H * W;
    const half* m_base = Mask + b * sm0 + yc * sm2 + xc * sm3 + sub * sm1;
    const float* fx_b = Flow + static_cast<int64_t>(b * 2) * L;
    const float* fy_b = fx_b + L;

    float logits[9];
    float mx = neg_inf();
#pragma unroll
    for (int o = 0; o < 9; ++o) {
        float lg = __half2float(m_base[o * 16 * sm1]) * LOG2E;
        logits[o] = lg;
        mx = fmaxf(mx, lg);
    }

    float den = 0.0f, ax = 0.0f, ay = 0.0f;
#pragma unroll
    for (int o = 0; o < 9; ++o) {
        float w = exp2_approx(logits[o] - mx);
        int yy = yc + (o / 3) - 1;
        int xx = xc + (o % 3) - 1;
        bool in_f = (yy >= 0 && yy < H && xx >= 0 && xx < W);
        float fx = in_f ? fx_b[yy * W + xx] : 0.0f;
        float fy = in_f ? fy_b[yy * W + xx] : 0.0f;
        den += w;
        ax = __fmaf_rn(w, fx, ax);
        ay = __fmaf_rn(w, fy, ay);
    }
    float inv = 4.0f * rcp_nr(den);
    int sy = sub >> 2;
    int sx = sub & 3;
    int out_w = W * 4;
    int out_h = H * 4;
    int64_t off = static_cast<int64_t>(yc * 4 + sy) * out_w + (xc * 4 + sx);
    half* ox = Out + static_cast<int64_t>(b * 2) * out_h * out_w;
    half* oy = ox + static_cast<int64_t>(out_h) * out_w;
    ox[off] = __float2half_rn(ax * inv);
    oy[off] = __float2half_rn(ay * inv);
}

static void configure_attributes_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto cfg_max_smem = [](const void* fn, int dyn_bytes = 0) {
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            if (dyn_bytes > 0) {
                cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes);
            }
        };
        auto cfg_l1 = [](const void* fn, int smem_pct) {
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, smem_pct);
        };
        cfg_max_smem((const void*)kernel_fused_ffn<4, false, true>);
        cfg_max_smem((const void*)kernel_fused_ffn<4, true, true>);
        cfg_l1((const void*)kernel_fused_ffn_ldg<4, 64, 2, false>, 50); // 64KB SMEM (2 CTA = 33.3KB) + 64KB L1!
        cfg_l1((const void*)kernel_fused_ffn_ldg<4, 64, 2, true>, 50);
        cfg_max_smem((const void*)kernel_fused_ffn_ldg_2m<false>); // 100KB SMEM (2 CTA x 48KB = 96KB) + 28KB L1!
        cfg_max_smem((const void*)kernel_fused_ffn_ldg_2m<true>);
        cfg_max_smem((const void*)kernel_global_corr_sym); // 100KB SMEM (2 CTA = 64KB + reserved!) -> 16 warps/SM!
        cfg_max_smem((const void*)kernel_coarse_prop_qk);
        cfg_max_smem((const void*)kernel_global_prop<1, 64>);
        cfg_max_smem((const void*)kernel_global_prop<2, 128>);
        cfg_max_smem((const void*)kernel_global_prop<4, 128>);
        cfg_max_smem((const void*)kernel_global_prop<8, 128>);
        cfg_max_smem((const void*)kernel_local_prop_r1<false>);
        cfg_max_smem((const void*)kernel_local_prop_r1<true>);
        cfg_l1((const void*)kernel_mask_conv3x3_direct<true>, 50); // 64KB SMEM (2 CTA = 47KB) + 64KB L1!
        cfg_l1((const void*)kernel_mask_conv3x3_direct<false>, 50);
        cfg_max_smem((const void*)kernel_mask_conv1x1<true>);
        cfg_max_smem((const void*)kernel_mask_conv1x1<false>);
    });
}

} // namespace

// ============================================================================
// C ABI Exports
// ============================================================================
MOTION_API int motion_sm89_init() {
    configure_attributes_once();
    return static_cast<int>(cudaGetLastError());
}

// mode:
//   0 = SMEM BM64  (4w, 2 CTA/SM, BN64, interleaved GELU, cp.async.cg) -> default for Fine batch!
//   4 = LDG  BM64  (4w, 2 CTA/SM, BN64, 0-barrier, 4-pref, 64KB L1!)   -> default for Fine endpt!
//   5 = LDG  BM64  (4w, 3 CTA/SM, BN32, 0-barrier, 64KB L1!)           -> default for Coarse!
//  -1 = auto (5 for Coarse, 4 for Fine endpoints, 0 for Fine batch)
MOTION_API int motion_fused_ffn(
    const void* X0, const void* X1, const void* X2, const void* X3,
    const void* A, const void* W_merge, const void* W_ffn_pack,
    const void* N1, const void* B1, const void* N2, const void* B2,
    const void* Order, void* Y,
    int streams, int length, float eps1, float eps2,
    int endpoints, int mode, cudaStream_t stream
) {
    configure_attributes_once();
    int m = mode;
    if (m < 0) {
        m = (length <= 8160) ? 5 : (endpoints ? 4 : 0);
    }
    dim3 grid((length + 63) / 64, streams, 1);
    if (m == 6) {
        dim3 grid128((length + 127) / 128, streams, 1);
        if (endpoints) {
            kernel_fused_ffn_ldg_2m<true><<<grid128, 128, 0, stream>>>(
                (const half*)X0, (const half*)X1, (const half*)X2, (const half*)X3,
                (const half*)A, (const uint4*)W_ffn_pack,
                (const half*)N1, (const half*)B1, (const half*)N2, (const half*)B2,
                (const int32_t*)Order, (half*)Y, length, eps1, eps2
            );
        } else {
            kernel_fused_ffn_ldg_2m<false><<<grid128, 128, 0, stream>>>(
                (const half*)X0, (const half*)X1, (const half*)X2, (const half*)X3,
                (const half*)A, (const uint4*)W_ffn_pack,
                (const half*)N1, (const half*)B1, (const half*)N2, (const half*)B2,
                (const int32_t*)Order, (half*)Y, length, eps1, eps2
            );
        }
    } else if (m == 4) {
        if (endpoints) {
            kernel_fused_ffn_ldg<4, 64, 2, true><<<grid, 128, 0, stream>>>(
                (const half*)X0, (const half*)X1, (const half*)X2, (const half*)X3,
                (const half*)A, (const uint4*)W_ffn_pack,
                (const half*)N1, (const half*)B1, (const half*)N2, (const half*)B2,
                (const int32_t*)Order, (half*)Y, length, eps1, eps2
            );
        } else {
            kernel_fused_ffn_ldg<4, 64, 2, false><<<grid, 128, 0, stream>>>(
                (const half*)X0, (const half*)X1, (const half*)X2, (const half*)X3,
                (const half*)A, (const uint4*)W_ffn_pack,
                (const half*)N1, (const half*)B1, (const half*)N2, (const half*)B2,
                (const int32_t*)Order, (half*)Y, length, eps1, eps2
            );
        }
    } else {
        if (endpoints) {
            kernel_fused_ffn<4, true, true><<<grid, 128, 0, stream>>>(
                (const half*)X0, (const half*)X1, (const half*)X2, (const half*)X3,
                (const half*)A, (const half*)W_merge, (const half*)W_ffn_pack,
                (const half*)N1, (const half*)B1, (const half*)N2, (const half*)B2,
                (const int32_t*)Order, (half*)Y, length, eps1, eps2
            );
        } else {
            kernel_fused_ffn<4, false, true><<<grid, 128, 0, stream>>>(
                (const half*)X0, (const half*)X1, (const half*)X2, (const half*)X3,
                (const half*)A, (const half*)W_merge, (const half*)W_ffn_pack,
                (const half*)N1, (const half*)B1, (const half*)N2, (const half*)B2,
                (const int32_t*)Order, (half*)Y, length, eps1, eps2
            );
        }
    }
    return static_cast<int>(cudaGetLastError());
}

MOTION_API int motion_global_corr_sym(
    const void* Q, void* Stats, void* Out, int H, int W, cudaStream_t stream
) {
    configure_attributes_once();
    int L = H * W;
    int qm = (L + 127) / 128;
    int kn = qm;
    FastDiv fd_w = make_fast_div(static_cast<uint32_t>(W));
    const half* Q0 = (const half*)Q;
    const half* Q1 = Q0 + static_cast<int64_t>(L) * 128;
    kernel_global_corr_sym<<<dim3(qm, kn, 1), 256, 0, stream>>>(
        Q0, Q1, (float4*)Stats, L, W, fd_w, qm, kn
    );
    kernel_merge_stats<true><<<dim3((L + 127) / 128, 2, 1), 128, 0, stream>>>(
        (const float4*)Stats, (float*)Out, L, W, fd_w, kn, kn
    );
    return static_cast<int>(cudaGetLastError());
}

MOTION_API int motion_coarse_prop_qk(
    const void* X, const void* W_q, const void* b_q,
    const void* W_k, const void* b_k,
    void* Q_out, void* K_out,
    int streams, int length, cudaStream_t stream
) {
    configure_attributes_once();
    dim3 grid((length + 63) / 64, streams, 1);
    kernel_coarse_prop_qk<<<grid, 128, 0, stream>>>(
        (const half*)X, (const half*)W_q, (const half*)b_q,
        (const half*)W_k, (const half*)b_k,
        (half*)Q_out, (half*)K_out, length
    );
    return static_cast<int>(cudaGetLastError());
}

MOTION_API int motion_global_prop(
    const void* Q, const void* K, const void* Flow,
    void* Stats, void* Out,
    int streams, int H, int W, int split_k, cudaStream_t stream
) {
    if (streams <= 0 || H <= 0 || W <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (split_k != 1 && split_k != 2 && split_k != 4 && split_k != 8) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    configure_attributes_once();
    int L = H * W;
    int total_tiles = (L + 63) >> 6;
    int eff_sk = split_k;
    while (eff_sk > 1 && eff_sk > total_tiles) {
        eff_sk >>= 1;
    }
    if (eff_sk > 1 && Stats == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    FastDiv fd_w = make_fast_div(static_cast<uint32_t>(W));
    if (eff_sk == 1) {
        int num_m = (L + 63) / 64;
        kernel_global_prop<1, 64><<<dim3(num_m, streams, 1), 128, 0, stream>>>(
            (const half*)Q, (const half*)K, (const float*)Flow,
            nullptr, (float*)Out, L
        );
    } else if (eff_sk == 2) {
        int num_m = (L + 127) / 128;
        kernel_global_prop<2, 128><<<dim3(num_m, 2, streams), 256, 0, stream>>>(
            (const half*)Q, (const half*)K, (const float*)Flow,
            (float4*)Stats, (float*)Out, L
        );
        kernel_merge_stats<false><<<dim3((L + 127) / 128, streams, 1), 128, 0, stream>>>(
            (const float4*)Stats, (float*)Out, L, W, fd_w, 2, 2
        );
    } else if (eff_sk == 4) {
        int num_m = (L + 127) / 128;
        kernel_global_prop<4, 128><<<dim3(num_m, 4, streams), 256, 0, stream>>>(
            (const half*)Q, (const half*)K, (const float*)Flow,
            (float4*)Stats, (float*)Out, L
        );
        kernel_merge_stats<false><<<dim3((L + 127) / 128, streams, 1), 128, 0, stream>>>(
            (const float4*)Stats, (float*)Out, L, W, fd_w, 4, 4
        );
    } else {
        int num_m = (L + 127) / 128;
        kernel_global_prop<8, 128><<<dim3(num_m, 8, streams), 256, 0, stream>>>(
            (const half*)Q, (const half*)K, (const float*)Flow,
            (float4*)Stats, (float*)Out, L
        );
        kernel_merge_stats<false><<<dim3((L + 127) / 128, streams, 1), 128, 0, stream>>>(
            (const float4*)Stats, (float*)Out, L, W, fd_w, 8, 8
        );
    }
    return static_cast<int>(cudaGetLastError());
}

MOTION_API int motion_upsample2x_mul2(
    const void* In, void* Out, int streams, int H, int W, cudaStream_t stream
) {
    int out_w = W * 2;
    int out_h = H * 2;
    float scale_y = (out_h > 1) ? (static_cast<float>(H - 1) / static_cast<float>(out_h - 1)) : 0.0f;
    float scale_x = (out_w > 1) ? (static_cast<float>(W - 1) / static_cast<float>(out_w - 1)) : 0.0f;
    dim3 grid((out_w + 31) / 32, (out_h + 7) / 8, streams * 2);
    kernel_upsample2x_mul2<<<grid, 256, 0, stream>>>(
        (const float*)In, (float*)Out, H, W, scale_y, scale_x
    );
    return static_cast<int>(cudaGetLastError());
}

MOTION_API int motion_pack_windows(
    const void* F, const void* WinPos, const void* Map, void* Y,
    int B, int H, int W, int win_len,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3, cudaStream_t stream
) {
    if (B <= 0 || H <= 0 || W <= 0 || win_len <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((reinterpret_cast<uintptr_t>(WinPos) & 15u) != 0 || (reinterpret_cast<uintptr_t>(Y) & 15u) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int L = H * W;
    FastDiv fd_w = make_fast_div(static_cast<uint32_t>(W));
    FastDiv fd_win = make_fast_div(static_cast<uint32_t>(win_len));
    dim3 grid((L + 7) / 8, B, 1);
    bool aligned_hwc = (s1 == 1)
        && ((reinterpret_cast<uintptr_t>(F) & 15u) == 0)
        && ((B == 1) || ((s0 & 7) == 0))
        && ((H == 1) || ((s2 & 7) == 0))
        && ((W == 1) || ((s3 & 7) == 0));
    if (aligned_hwc) {
        kernel_pack_windows<true><<<grid, 128, 0, stream>>>(
            (const half*)F, (const half*)WinPos, (const int32_t*)Map, (half*)Y,
            W, fd_w, L, win_len, fd_win, s0, s1, s2, s3
        );
    } else {
        kernel_pack_windows<false><<<grid, 128, 0, stream>>>(
            (const half*)F, (const half*)WinPos, (const int32_t*)Map, (half*)Y,
            W, fd_w, L, win_len, fd_win, s0, s1, s2, s3
        );
    }
    return static_cast<int>(cudaGetLastError());
}

MOTION_API int motion_warped_sample(
    const void* F0, const void* F1, const void* Flow,
    const void* WinPos, const void* Map, void* Out,
    int H, int W, int win_len,
    int64_t s1, int64_t s2, int64_t s3, cudaStream_t stream
) {
    if (H <= 0 || W <= 0 || win_len <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((reinterpret_cast<uintptr_t>(WinPos) & 15u) != 0 || (reinterpret_cast<uintptr_t>(Out) & 15u) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int L = H * W;
    FastDiv fd_w = make_fast_div(static_cast<uint32_t>(W));
    FastDiv fd_win = make_fast_div(static_cast<uint32_t>(win_len));
    float inv_wm1 = (W > 1) ? (1.0f / static_cast<float>(W - 1)) : 0.0f;
    float inv_hm1 = (H > 1) ? (1.0f / static_cast<float>(H - 1)) : 0.0f;
    dim3 grid((L + 7) / 8, 2, 1);
    bool aligned_hwc = (s1 == 1)
        && ((reinterpret_cast<uintptr_t>(F0) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(F1) & 15u) == 0)
        && ((H == 1) || ((s2 & 7) == 0))
        && ((W == 1) || ((s3 & 7) == 0));
    if (aligned_hwc) {
        kernel_warped_sample<true><<<grid, 128, 0, stream>>>(
            (const half*)F0, (const half*)F1, (const float*)Flow,
            (const half*)WinPos, (const int32_t*)Map, (half*)Out,
            H, W, fd_w, L, win_len, fd_win, inv_wm1, inv_hm1, s1, s2, s3
        );
    } else {
        kernel_warped_sample<false><<<grid, 128, 0, stream>>>(
            (const half*)F0, (const half*)F1, (const float*)Flow,
            (const half*)WinPos, (const int32_t*)Map, (half*)Out,
            H, W, fd_w, L, win_len, fd_win, inv_wm1, inv_hm1, s1, s2, s3
        );
    }
    return static_cast<int>(cudaGetLastError());
}

MOTION_API int motion_local_corr_r4(
    const void* Q, const void* K, void* Out, int B, int H, int W, cudaStream_t stream
) {
    if (B <= 0 || H <= 0 || W <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    dim3 grid((W + 15) / 16, (H + 3) / 4, B);
    kernel_local_corr_r4<<<grid, 128, 0, stream>>>(
        (const half*)Q, (const half*)K, (float*)Out, H, W
    );
    return static_cast<int>(cudaGetLastError());
}

MOTION_API int motion_local_prop_r1(
    const void* Source, const void* Fine, const void* Coarse,
    const void* W_qkt_T, const void* BiasQK, const void* WeightBK, const void* ConstBK,
    void* Out, void* Packed,
    int B, int H, int W, int pad_c, cudaStream_t stream
) {
    if (B <= 0 || H <= 0 || W <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (Packed != nullptr && pad_c < 130) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    configure_attributes_once();
    dim3 grid((W + 15) / 16, (H + 7) / 8, B);
    if (Packed != nullptr) {
        kernel_local_prop_r1<true><<<grid, 256, 0, stream>>>(
            (const half*)Source, (const float*)Fine, (const float*)Coarse,
            (const half*)W_qkt_T, (const half*)BiasQK, (const float*)WeightBK, (const float*)ConstBK,
            (float*)Out, (half*)Packed, H, W, pad_c
        );
    } else {
        kernel_local_prop_r1<false><<<grid, 256, 0, stream>>>(
            (const half*)Source, (const float*)Fine, (const float*)Coarse,
            (const half*)W_qkt_T, (const half*)BiasQK, (const float*)WeightBK, (const float*)ConstBK,
            (float*)Out, nullptr, H, W, pad_c
        );
    }
    return static_cast<int>(cudaGetLastError());
}

MOTION_API int motion_mask_conv3x3_direct(
    const void* Flow, const void* Source, const void* Packed,
    const void* W_feat, const void* W_flow, const void* Bias,
    void* Mid, int B, int H, int W, int in_c, cudaStream_t stream
) {
    configure_attributes_once();
    dim3 grid((W + 15) / 16, (H + 7) / 8, B * 4);
    if (Packed == nullptr) {
        kernel_mask_conv3x3_direct<true><<<grid, 256, 0, stream>>>(
            (const float*)Flow, (const half*)Source, nullptr,
            (const uint4*)W_feat, (const half*)W_flow, (const float*)Bias,
            (half*)Mid, H, W, 130
        );
    } else {
        kernel_mask_conv3x3_direct<false><<<grid, 256, 0, stream>>>(
            nullptr, nullptr, (const half*)Packed,
            (const uint4*)W_feat, (const half*)W_flow, (const float*)Bias,
            (half*)Mid, H, W, in_c
        );
    }
    return static_cast<int>(cudaGetLastError());
}

MOTION_API int motion_mask_conv1x1_convex4x(
    const void* Mid, const void* W_1x1_pack, const void* Bias_1x1,
    const void* Flow, void* Out, int B, int H, int W, cudaStream_t stream
) {
    configure_attributes_once();
    int L = H * W;
    FastDiv fd_w = make_fast_div(static_cast<uint32_t>(W));
    dim3 grid((L + 63) / 64, B, 1);
    kernel_mask_conv1x1<true><<<grid, 128, 0, stream>>>(
        (const half*)Mid, (const half*)W_1x1_pack, (const float*)Bias_1x1,
        (const float*)Flow, (half*)Out, H, W, fd_w
    );
    return static_cast<int>(cudaGetLastError());
}

MOTION_API int motion_mask_conv1x1_only(
    const void* Mid, const void* W_1x1_pack, const void* Bias_1x1,
    void* Mask_out, int B, int H, int W, cudaStream_t stream
) {
    configure_attributes_once();
    int L = H * W;
    FastDiv fd_w = make_fast_div(static_cast<uint32_t>(W));
    dim3 grid((L + 63) / 64, B, 1);
    kernel_mask_conv1x1<false><<<grid, 128, 0, stream>>>(
        (const half*)Mid, (const half*)W_1x1_pack, (const float*)Bias_1x1,
        nullptr, (half*)Mask_out, H, W, fd_w
    );
    return static_cast<int>(cudaGetLastError());
}

MOTION_API int motion_convex4x(
    const void* Mask, const void* Flow, void* Out,
    int B, int H, int W,
    int64_t sm0, int64_t sm1, int64_t sm2, int64_t sm3, cudaStream_t stream
) {
    dim3 grid((W + 15) / 16, H, B);
    kernel_convex4x<<<grid, 256, 0, stream>>>(
        (const half*)Mask, (const float*)Flow, (half*)Out, H, W, sm0, sm1, sm2, sm3
    );
    return static_cast<int>(cudaGetLastError());
}
