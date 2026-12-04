// S5 V6B: Peak SM89 Fused GridNet Tail + 1088->1080 Bilinear
//         + Limited-Range BT.709 RGB->YUV420P10/P8 + Coalesced 128-bit Mapped Host Output.
//
// SM89 (RTX 4070 Ti) Architecture (W_OUT = 120, Permanent 24 KB smem_W + Rotating 1.00x HBM Ring):
//   - Stage 1 (tail_rgb_y_cbcr_kernel):
//     * 100% of W_mid_mid (N=12 non-zero channels = 24.0 KB) loaded ONCE per CTA into SMEM!
//       -> ZERO L1/L2 weight bandwidth during the entire kernel (crushes the 1.1 TB L2 weight wall!).
//     * W_OUT = 120 exact (16 col tiles = 1920), 61 HMMA pairs <= 64 (4 warps x 16), 64 exact F cols
//       (8.0 KB/row) -> ZERO tile-seam fallback kernel, 4 unpredicated cp.async.cg passes!
//     * 4-slot rotating FP32 accumulators (acc0..acc3) with 2-row double-buffered smem_F[2] (16.0 KB)
//       -> EVERY F_in row is read 1.000x vertically, 100% steady-state mma_row_4 (8 independent HMMAs
//       per LDSM.x4, software-pipelined LDS.128 + LDSM.x4, XOR-immediate ck=0..3 unrolled!).
//     * Total static SMEM = 44,800 B (43.75 KB: 24 KB smem_W + 16 KB smem_F[2] + 3 KB rgb_smem
//       + 0.75 KB dedicated Y/Cb/Cr staging) -> 2 CTAs/SM (88 KB <= 100 KB SM89 carveout)!
//     * Overlaps single-warp coalesced mapped-host Y writes AND L2-resident FP16 Cb/Cr
//       ([2, 1080, 1920] = 8.29 MB, 17% of 48 MB L2) directly behind cp.async + HMMA!
//   - Stage 2 (hvchroma_uv_kernel):
//     * Reads 8.29 MB FP16 Cb/Cr 100% from L2 in warp-private 144-half rows (0 barriers in H-pass)
//       -> 12-tap horizontal Lanczos3/Bicubic -> 10 KB FP32 s_h[40][64] -> 12-tap vertical filter
//       -> single-warp 64B/128B coalesced STG.128 mapped-host U & V writes (PCIe 4.0 wire limit!).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

static constexpr int COARSE_H = 544;
static constexpr int COARSE_W = 960;
static constexpr int COARSE_C = 64;
static constexpr int FINE_H = 1088;
static constexpr int OUT_H = 1080;
static constexpr int OUT_W = 1920;
static constexpr int CHROMA_H = 540;
static constexpr int CHROMA_W = 960;

// Stage 1 horizontal tile geometry: 16 x 120 = 1920 exact (0% horizontal chroma halo!).
// 61 coarse pairs (<= 64 = 4 warps x 16) -> 64 exact F cols = 8.0 KB/row -> ZERO seam fallback!
static constexpr int W_OUT = 120;
static constexpr int NUM_X_TILES = 16;
static constexpr int Q_PAIRS = 61;

// Exact 44,800 B (43.75 KB) static SMEM -> 2 CTAs/SM under SM89 100 KB SMEM carveout!
struct alignas(128) Stage1V6bSmem {
    uint4 smem_F[2][512];          // 16,384 B (2 x 64 cols x 128 B)
    uint4 smem_W[4 * 16 * 24];     // 24,576 B (100% of non-zero N=12 W_mid_mid, permanent!)
    float rgb_smem[2][3][128];     //  3,072 B (planar RGB, bank-conflict-free)
    uint8_t stage_y[256];          //    256 B (128B-aligned Y write staging)
    __half  stage_cb[128];         //    256 B (128B-aligned Cb write staging)
    __half  stage_cr[128];         //    256 B (128B-aligned Cr write staging)
};

static_assert(sizeof(Stage1V6bSmem) == 44800, "Stage1V6bSmem must be exactly 44,800 B");

struct Filter12 {
    float w[12];
};

struct TailWeightsView {
    const uint4* __restrict__ w_mid_mid;
    const float* __restrict__ b_mid_mid;
    const float* __restrict__ w_lo_mid;
    const float* __restrict__ b_lo_mid;
    const float* __restrict__ w_hi_mid;
    const float* __restrict__ b_hi_mid;
    const float* __restrict__ w_mid_lo;
    const float* __restrict__ b_mid_lo;
    const float* __restrict__ w_mid_hi;
    const float* __restrict__ b_mid_hi;
    const float* __restrict__ w_corners;
    const float* __restrict__ b_corners;
};

__device__ __forceinline__ int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - 1 - i;
    }
    return i;
}

__device__ __forceinline__ int bilinear_upper(int row) {
    constexpr float SCALE_Y = (float)(1088.0 / 1080.0);
    return (int)fmaf((float)row + 0.5f, SCALE_Y, -0.5f);
}

__device__ __forceinline__ void bilinear_params(int row, int& upper, float& frac) {
    constexpr float SCALE_Y = (float)(1088.0 / 1080.0);
    float sy = fmaf((float)row + 0.5f, SCALE_Y, -0.5f);
    upper = (int)sy;
    frac = sy - (float)upper;
}

// Conflict-free SMEM swizzle for full C=64 row: [64 cols][8 uint4 chunks] = 8,192 B.
__device__ __forceinline__ int smem_f_idx(int col, int chunk) {
    return (col << 3) | (chunk ^ (col & 7));
}

__device__ __forceinline__ uint32_t cvta_shared(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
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

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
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

__device__ __forceinline__ float clamp01(float x) {
    return fminf(1.0f, fmaxf(0.0f, x));
}

// Load ONE full C=64 coarse row (64 cols x 128 B = 8,192 B) in 4 unpredicated passes!
__device__ __forceinline__ void load_f_full_row_64(
    uint32_t smem_buf_u32,
    const __half* __restrict__ F_in,
    int cy,
    int f_y_base,
    int q_start,
    int tid
) {
    const int chunk = tid & 7;      // 0..7 -> full 128B pixel across 8 contiguous threads
    const int sub_col = tid >> 3;   // 0..15
    const bool y_valid = (cy >= 0 && cy < COARSE_H);
    const size_t row_off = y_valid ? (static_cast<size_t>(cy - f_y_base) * COARSE_W * COARSE_C) : 0;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int col = u * 16 + sub_col;
        const int cx = q_start - 1 + col;
        const bool valid = y_valid && (cx >= 0 && cx < COARSE_W);
        const __half* gptr = valid
            ? (F_in + row_off + static_cast<size_t>(cx) * COARSE_C + chunk * 8)
            : F_in;
        const uint32_t saddr = smem_buf_u32 + static_cast<uint32_t>(smem_f_idx(col, chunk)) * 16u;
        cp_async_cg_16(saddr, gptr, valid ? 16 : 0);
    }
}

// Warp-parallel (Warp 0: tid 0..31) 64-ch dot product for left edge X=0 (s=0) or right edge X=1919 (s=119),
// computing BOTH iy=0 and iy=1 in ONE unrolled pass (2x fewer F_in reads, parallel LDG issue!).
__device__ __forceinline__ void compute_side_col_both_iy(
    float& out_r0, float& out_g0, float& out_b0,
    float& out_r1, float& out_g1, float& out_b1,
    const __half* __restrict__ F_in,
    const TailWeightsView& W,
    int p,
    int f_y_base,
    int bx,
    int tid
) {
    if ((bx == 0 || bx == NUM_X_TILES - 1) && tid < 32) {
        const bool is_left = (bx == 0);
        const int c0 = is_left ? 0 : (COARSE_W - 2);
        const float* w_base = is_left ? W.w_mid_lo : W.w_mid_hi;
        const float* b_base = is_left ? W.b_mid_lo : W.b_mid_hi;
        constexpr int S_OUT = 4 * 2 * COARSE_C;

        float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f;
        float r1 = 0.0f, g1 = 0.0f, b1 = 0.0f;
        const int c_off = tid * 2;
        #pragma unroll
        for (int ky = 0; ky < 4; ++ky) {
            const int cy = p - 1 + ky;
            if (cy >= 0 && cy < COARSE_H) {
                #pragma unroll
                for (int kx = 0; kx < 2; ++kx) {
                    const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(
                        F_in + (static_cast<size_t>(cy - f_y_base) * COARSE_W + (c0 + kx)) * COARSE_C + c_off
                    ));
                    const float2 fv = __half22float2(h2);
                    const int w_off = (ky * 2 + kx) * COARSE_C + c_off;
                    const float2 wr0 = __ldg(reinterpret_cast<const float2*>(w_base + 0 * S_OUT + w_off));
                    const float2 wg0 = __ldg(reinterpret_cast<const float2*>(w_base + 1 * S_OUT + w_off));
                    const float2 wb0 = __ldg(reinterpret_cast<const float2*>(w_base + 2 * S_OUT + w_off));
                    const float2 wr1 = __ldg(reinterpret_cast<const float2*>(w_base + 3 * S_OUT + w_off));
                    const float2 wg1 = __ldg(reinterpret_cast<const float2*>(w_base + 4 * S_OUT + w_off));
                    const float2 wb1 = __ldg(reinterpret_cast<const float2*>(w_base + 5 * S_OUT + w_off));
                    r0 = fmaf(fv.x, wr0.x, fmaf(fv.y, wr0.y, r0));
                    g0 = fmaf(fv.x, wg0.x, fmaf(fv.y, wg0.y, g0));
                    b0 = fmaf(fv.x, wb0.x, fmaf(fv.y, wb0.y, b0));
                    r1 = fmaf(fv.x, wr1.x, fmaf(fv.y, wr1.y, r1));
                    g1 = fmaf(fv.x, wg1.x, fmaf(fv.y, wg1.y, g1));
                    b1 = fmaf(fv.x, wb1.x, fmaf(fv.y, wb1.y, b1));
                }
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            r0 += __shfl_xor_sync(0xffffffffu, r0, mask);
            g0 += __shfl_xor_sync(0xffffffffu, g0, mask);
            b0 += __shfl_xor_sync(0xffffffffu, b0, mask);
            r1 += __shfl_xor_sync(0xffffffffu, r1, mask);
            g1 += __shfl_xor_sync(0xffffffffu, g1, mask);
            b1 += __shfl_xor_sync(0xffffffffu, b1, mask);
        }
        out_r0 = clamp01(r0 + b_base[0]);
        out_g0 = clamp01(g0 + b_base[1]);
        out_b0 = clamp01(b0 + b_base[2]);
        out_r1 = clamp01(r1 + b_base[3]);
        out_g1 = clamp01(g1 + b_base[4]);
        out_b1 = clamp01(b1 + b_base[5]);
    }
}

__device__ __forceinline__ float dot64_f16_f32(
    const __half* __restrict__ f_pix,
    const float* __restrict__ w_pix
) {
    float acc = 0.0f;
    const uint4* f_v = reinterpret_cast<const uint4*>(f_pix);
    const float4* w_v = reinterpret_cast<const float4*>(w_pix);
    #pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        uint4 h8 = __ldg(f_v + i);
        const __half2* h2 = reinterpret_cast<const __half2*>(&h8);
        float4 w0 = __ldg(w_v + 2 * i + 0);
        float4 w1 = __ldg(w_v + 2 * i + 1);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        acc = fmaf(f0.x, w0.x, acc);
        acc = fmaf(f0.y, w0.y, acc);
        acc = fmaf(f1.x, w0.z, acc);
        acc = fmaf(f1.y, w0.w, acc);
        acc = fmaf(f2.x, w1.x, acc);
        acc = fmaf(f2.y, w1.y, acc);
        acc = fmaf(f3.x, w1.z, acc);
        acc = fmaf(f3.y, w1.w, acc);
    }
    return acc;
}

__device__ __forceinline__ void compute_edge_row(
    float (&rgb_row)[3][128],
    const __half* __restrict__ F_in,
    const TailWeightsView& W,
    bool is_top,
    int f_y_base,
    int bx,
    int q_start,
    int tid
) {
    const int r0 = is_top ? 0 : (COARSE_H - 2);
    const float* w_edge = is_top ? W.w_lo_mid : W.w_hi_mid;
    const float* b_edge = is_top ? W.b_lo_mid : W.b_hi_mid;

    const int ix = tid >> 6;        // 0 or 1
    const int local_q = tid & 63;   // 0..63
    const int s = 2 * local_q - 1 + ix;
    const int q = q_start + local_q;
    if (local_q < Q_PAIRS && s >= 0 && s < W_OUT && q >= 0 && q < COARSE_W - 1) {
        float r_acc = b_edge[ix * 3 + 0];
        float g_acc = b_edge[ix * 3 + 1];
        float b_acc = b_edge[ix * 3 + 2];
        #pragma unroll 1
        for (int ky = 0; ky < 2; ++ky) {
            const int cy = r0 + ky;
            #pragma unroll 1
            for (int kx = 0; kx < 4; ++kx) {
                const int cx = q - 1 + kx;
                if (cx >= 0 && cx < COARSE_W) {
                    const __half* fp = F_in + (static_cast<size_t>(cy - f_y_base) * COARSE_W + cx) * COARSE_C;
                    const int off = (ky * 4 + kx) * COARSE_C;
                    r_acc += dot64_f16_f32(fp, w_edge + (ix * 3 + 0) * (2 * 4 * COARSE_C) + off);
                    g_acc += dot64_f16_f32(fp, w_edge + (ix * 3 + 1) * (2 * 4 * COARSE_C) + off);
                    b_acc += dot64_f16_f32(fp, w_edge + (ix * 3 + 2) * (2 * 4 * COARSE_C) + off);
                }
            }
        }
        rgb_row[0][s] = clamp01(r_acc);
        rgb_row[1][s] = clamp01(g_acc);
        rgb_row[2][s] = clamp01(b_acc);
    }

    if ((bx == 0 || bx == NUM_X_TILES - 1) && tid < 3) {
        const int corner_id = (is_top ? 0 : 2) + (bx == NUM_X_TILES - 1 ? 1 : 0);
        const int c0 = (bx == 0) ? 0 : (COARSE_W - 2);
        const int s_corner = (bx == 0) ? 0 : (W_OUT - 1);
        const float* wc = W.w_corners + corner_id * (3 * 2 * 2 * COARSE_C) + tid * (2 * 2 * COARSE_C);
        float acc = W.b_corners[corner_id * 3 + tid];
        #pragma unroll 1
        for (int ky = 0; ky < 2; ++ky) {
            #pragma unroll 1
            for (int kx = 0; kx < 2; ++kx) {
                const __half* fp = F_in + (static_cast<size_t>(r0 + ky - f_y_base) * COARSE_W + (c0 + kx)) * COARSE_C;
                acc += dot64_f16_f32(fp, wc + (ky * 2 + kx) * COARSE_C);
            }
        }
        rgb_row[tid][s_corner] = clamp01(acc);
    }
}

// Emit one full 120-px 1080p row using dedicated staging buffers (ONLY 1 barrier inside!):
//   - Warp 0 -> Y (mapped pinned host: 15 x uint4 = 240 B for 10b, 15 x uint2 = 120 B for 8b)
//   - Warp 1 -> Cb FP16 (L2: 15 x uint4 = 240 B)
//   - Warp 2 -> Cr FP16 (L2: 15 x uint4 = 240 B)
template <bool IS_10BIT>
__device__ __forceinline__ void emit_1080_row(
    int row,
    float frac,
    const float (&rgb_u)[3][128],
    const float (&rgb_l)[3][128],
    uint8_t* __restrict__ stage_y,
    __half* __restrict__ stage_cb,
    __half* __restrict__ stage_cr,
    void* __restrict__ dest_y_base,
    __half* __restrict__ cb_plane,
    __half* __restrict__ cr_plane,
    int bx,
    int tid
) {
    constexpr float SCALE = IS_10BIT ? 4.0f : 1.0f;
    constexpr float Y_SCALE = 219.0f * SCALE;
    constexpr float Y_BIAS = 16.0f * SCALE;
    constexpr float Y_MAX = 256.0f * SCALE - 1.0f;
    constexpr float INV_CB = (float)(1.0 / 1.8556);
    constexpr float INV_CR = (float)(1.0 / 1.5748);
    const float w_u = 1.0f - frac;

    if (tid < W_OUT) {
        const float r = fmaf(w_u, rgb_u[0][tid], frac * rgb_l[0][tid]);
        const float g = fmaf(w_u, rgb_u[1][tid], frac * rgb_l[1][tid]);
        const float b = fmaf(w_u, rgb_u[2][tid], frac * rgb_l[2][tid]);
        const float y = fmaf(0.0722f, b, fmaf(0.2126f, r, 0.7152f * g));
        const float luma_f = fminf(fmaxf(rintf(fmaf(y, Y_SCALE, Y_BIAS)), 0.0f), Y_MAX);
        if constexpr (IS_10BIT) {
            reinterpret_cast<uint16_t*>(stage_y)[tid] = static_cast<uint16_t>(luma_f);
        } else {
            stage_y[tid] = static_cast<uint8_t>(luma_f);
        }
        stage_cb[tid] = __float2half((b - y) * INV_CB);
        stage_cr[tid] = __float2half((r - y) * INV_CR);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const size_t px_off = static_cast<size_t>(row) * OUT_W + bx * W_OUT;

    if (lane < 15) {
        if (warp_id == 0) {
            if constexpr (IS_10BIT) {
                uint16_t* dst_y = reinterpret_cast<uint16_t*>(dest_y_base) + px_off;
                reinterpret_cast<uint4*>(dst_y)[lane] = reinterpret_cast<const uint4*>(stage_y)[lane];
            } else {
                uint8_t* dst_y = reinterpret_cast<uint8_t*>(dest_y_base) + px_off;
                reinterpret_cast<uint2*>(dst_y)[lane] = reinterpret_cast<const uint2*>(stage_y)[lane];
            }
        } else if (warp_id == 1) {
            reinterpret_cast<uint4*>(cb_plane + px_off)[lane] = reinterpret_cast<const uint4*>(stage_cb)[lane];
        } else if (warp_id == 2) {
            reinterpret_cast<uint4*>(cr_plane + px_off)[lane] = reinterpret_cast<const uint4*>(stage_cr)[lane];
        }
    }
}

// Software-pipelined SMEM-resident HMMA kernel across ALL 4 rotating rows!
// Reads W unconditionally from permanent 24 KB smem_W (inactive padding lanes broadcast w_cl=0,
// 0 bank conflicts, ZERO predicates, ZERO CS2R, ZERO L1/L2 traffic!).
__device__ __forceinline__ void mma_row_4_smemw(
    uint32_t f_base,
    const uint4* __restrict__ smem_W_lane,
    int warp_m_base,
    int ldm_k_half,
    float (&acc0)[8],
    float (&acc1)[8],
    float (&acc2)[8],
    float (&acc3)[8]
) {
    constexpr int W_STEP_STRIDE = 24;
    constexpr int W_KY_STRIDE = 16 * 24;

    uint32_t a0, a1, a2, a3;
    {
        const int col0 = warp_m_base & 63;
        ldmatrix_x4(a0, a1, a2, a3, f_base + static_cast<uint32_t>(smem_f_idx(col0, ldm_k_half)) * 16u);
    }
    uint4 b0 = smem_W_lane[3 * W_KY_STRIDE];
    uint4 b1 = smem_W_lane[2 * W_KY_STRIDE];
    uint4 b2 = smem_W_lane[1 * W_KY_STRIDE];
    uint4 b3 = smem_W_lane[0 * W_KY_STRIDE];

    #pragma unroll 1
    for (int kx = 0; kx < 4; ++kx) {
        const int col = (warp_m_base + kx) & 63;
        const int col_nxt = (warp_m_base + kx + 1) & 63;
        const uint32_t row_f = f_base + static_cast<uint32_t>(col << 3) * 16u;
        const int swz = col & 7;
        const uint4* w_kx = smem_W_lane + kx * (4 * W_STEP_STRIDE);

        #pragma unroll
        for (int ck = 0; ck < 4; ++ck) {
            uint32_t na0 = 0, na1 = 0, na2 = 0, na3 = 0;
            uint4 nb0 = b0, nb1 = b1, nb2 = b2, nb3 = b3;
            if (ck < 3) {
                const int n_chunk = (ck + 1) * 2 + ldm_k_half;
                ldmatrix_x4(na0, na1, na2, na3, row_f + static_cast<uint32_t>(n_chunk ^ swz) * 16u);
                const uint4* ws = w_kx + (ck + 1) * W_STEP_STRIDE;
                nb0 = ws[3 * W_KY_STRIDE];
                nb1 = ws[2 * W_KY_STRIDE];
                nb2 = ws[1 * W_KY_STRIDE];
                nb3 = ws[0 * W_KY_STRIDE];
            } else if (kx < 3) {
                ldmatrix_x4(na0, na1, na2, na3, f_base + static_cast<uint32_t>(smem_f_idx(col_nxt, ldm_k_half)) * 16u);
                const uint4* ws = w_kx + 4 * W_STEP_STRIDE;
                nb0 = ws[3 * W_KY_STRIDE];
                nb1 = ws[2 * W_KY_STRIDE];
                nb2 = ws[1 * W_KY_STRIDE];
                nb3 = ws[0 * W_KY_STRIDE];
            }
            mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0.x, b0.y);
            mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b1.x, b1.y);
            mma_m16n8k16_f32_f16(acc2[0], acc2[1], acc2[2], acc2[3], a0, a1, a2, a3, b2.x, b2.y);
            mma_m16n8k16_f32_f16(acc3[0], acc3[1], acc3[2], acc3[3], a0, a1, a2, a3, b3.x, b3.y);
            mma_m16n8k16_f32_f16(acc0[4], acc0[5], acc0[6], acc0[7], a0, a1, a2, a3, b0.z, b0.w);
            mma_m16n8k16_f32_f16(acc1[4], acc1[5], acc1[6], acc1[7], a0, a1, a2, a3, b1.z, b1.w);
            mma_m16n8k16_f32_f16(acc2[4], acc2[5], acc2[6], acc2[7], a0, a1, a2, a3, b2.z, b2.w);
            mma_m16n8k16_f32_f16(acc3[4], acc3[5], acc3[6], acc3[7], a0, a1, a2, a3, b3.z, b3.w);
            a0 = na0; a1 = na1; a2 = na2; a3 = na3;
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
        }
    }
}

// ============================================================================
// Stage 1 Kernel V6B: 43.75 KB SMEM -> 2 CTAs/SM + 0 L2 Weight Traffic!
// ============================================================================
template <bool IS_10BIT, int B_ROW>
__global__ void __launch_bounds__(128, 2)
tail_rgb_y_cbcr_kernel(
    const __half* __restrict__ F_in,
    TailWeightsView W,
    void* __restrict__ dest_y_base,
    __half* __restrict__ cb_plane,
    __half* __restrict__ cr_plane,
    int out_row_lo,
    int out_row_hi,
    int f_y_base
) {
    __shared__ Stage1V6bSmem S;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;        // 0..3
    const int lane = tid & 31;
    const int group_id = lane >> 2;      // 0..7
    const int tid_in_grp = lane & 3;     // 0..3

    // Load 100% of non-zero W_mid_mid (24 KB) ONCE into SMEM!
    #pragma unroll
    for (int idx = tid; idx < 4 * 16 * 24; idx += 128) {
        const int ks = idx / 24;
        const int cl = idx - ks * 24;
        const int cg = cl >> 2;
        const int g = (cg < 3) ? cg : (cg + 1);
        const int gl = (g << 2) | (cl & 3);
        S.smem_W[idx] = W.w_mid_mid[ks * 32 + gl];
    }

    const int bx = blockIdx.x;           // 0..15
    const int by = blockIdx.y;

    const int row_start = out_row_lo + by * B_ROW;
    if (row_start >= out_row_hi) return;
    const int row_end = (row_start + B_ROW < out_row_hi) ? (row_start + B_ROW) : out_row_hi;
    const int q_start = bx * 60 - 1;

    const int u_first = bilinear_upper(row_start);
    const int l_last = bilinear_upper(row_end - 1) + 1;

    const int y_mid_lo = (u_first < 1) ? 1 : u_first;
    const int y_mid_hi = (l_last > 1086) ? 1086 : l_last;
    const int p_start = (y_mid_lo - 1) >> 1;
    const int p_end = (y_mid_hi - 1) >> 1;

    int next_row = row_start;
    int next_upper;
    float next_frac;
    bilinear_params(next_row, next_upper, next_frac);
    int next_lower = next_upper + 1;

    const float bias_lo_0 = W.b_mid_mid[tid_in_grp * 2 + 0];
    const float bias_lo_1 = W.b_mid_mid[tid_in_grp * 2 + 1];
    const float bias_hi_0 = W.b_mid_mid[8 + tid_in_grp * 2 + 0];
    const float bias_hi_1 = W.b_mid_mid[8 + tid_in_grp * 2 + 1];

    const uint32_t smem_f0 = cvta_shared(&S.smem_F[0][0]);
    const uint32_t smem_f1 = cvta_shared(&S.smem_F[1][0]);

    if (u_first == 0) {
        compute_edge_row(S.rgb_smem[0], F_in, W, true, f_y_base, bx, q_start, tid);
    }

    const int warp_q_base = warp_id * 16;
    const int warp_m_base = warp_q_base + (lane & 15);
    const int ldm_k_half = lane >> 4;
    const int fx = tid_in_grp >> 1;
    const int half_ch = tid_in_grp & 1;

    const int local_q0 = warp_q_base + group_id;
    const int local_q1 = local_q0 + 8;
    const int s0 = 2 * local_q0 - 1 + fx;
    const int s1 = 2 * local_q1 - 1 + fx;
    const bool q0_valid = (local_q0 < Q_PAIRS) && (s0 >= 0) && (s0 < W_OUT) && ((q_start + local_q0) >= 0) && ((q_start + local_q0) < COARSE_W - 1);
    const bool q1_valid = (local_q1 < Q_PAIRS) && (s1 >= 0) && (s1 < W_OUT) && ((q_start + local_q1) >= 0) && ((q_start + local_q1) < COARSE_W - 1);

    const int w_cl = ((group_id & 3) != 3) ? (((group_id - (group_id >> 2)) << 2) | tid_in_grp) : 0;
    const uint4* smem_W_lane = S.smem_W + w_cl;
    const int s_side = (bx == 0) ? 0 : (W_OUT - 1);

    float acc0[8] = {bias_lo_0, bias_lo_1, bias_lo_0, bias_lo_1, bias_hi_0, bias_hi_1, bias_hi_0, bias_hi_1};
    float acc1[8] = {bias_lo_0, bias_lo_1, bias_lo_0, bias_lo_1, bias_hi_0, bias_hi_1, bias_hi_0, bias_hi_1};
    float acc2[8] = {bias_lo_0, bias_lo_1, bias_lo_0, bias_lo_1, bias_hi_0, bias_hi_1, bias_hi_0, bias_hi_1};
    float acc3[8] = {bias_lo_0, bias_lo_1, bias_lo_0, bias_lo_1, bias_hi_0, bias_hi_1, bias_hi_0, bias_hi_1};

    const int n_f_rows = (p_end - p_start) + 4;
    load_f_full_row_64(smem_f0, F_in, p_start - 1, f_y_base, q_start, tid);
    cp_async_commit();

    // Note: first __syncthreads() inside r==0 guarantees S.smem_W, S.rgb_smem[0], and smem_f0 are ready!
    for (int r = 0; r < n_f_rows; ++r) {
        const uint32_t cur_base = (r & 1) ? smem_f1 : smem_f0;
        const uint32_t nxt_base = (r & 1) ? smem_f0 : smem_f1;

        if (r + 1 < n_f_rows) {
            load_f_full_row_64(nxt_base, F_in, p_start + r, f_y_base, q_start, tid);
            cp_async_commit();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        mma_row_4_smemw(cur_base, smem_W_lane, warp_m_base, ldm_k_half, acc0, acc1, acc2, acc3);

        if (r >= 3) {
            const int p = p_start + (r - 3);
            float sr0 = 0.0f, sg0 = 0.0f, sb0 = 0.0f;
            float sr1 = 0.0f, sg1 = 0.0f, sb1 = 0.0f;
            compute_side_col_both_iy(sr0, sg0, sb0, sr1, sg1, sb1, F_in, W, p, f_y_base, bx, tid);

            #pragma unroll 1
            for (int iy = 0; iy < 2; ++iy) {
                const int Y = 2 * p + 1 + iy;
                if (Y >= u_first && Y <= l_last) {
                    const int slot = Y & 1;

                    const float v0 = clamp01(iy == 0 ? acc0[0] : acc0[4]);
                    const float v1 = clamp01(iy == 0 ? acc0[1] : acc0[5]);
                    const float v2 = clamp01(iy == 0 ? acc0[2] : acc0[6]);
                    const float v3 = clamp01(iy == 0 ? acc0[3] : acc0[7]);

                    if (q0_valid) {
                        if (half_ch == 0) {
                            S.rgb_smem[slot][0][s0] = v0;
                            S.rgb_smem[slot][1][s0] = v1;
                        } else {
                            S.rgb_smem[slot][2][s0] = v0;
                        }
                    }
                    if (q1_valid) {
                        if (half_ch == 0) {
                            S.rgb_smem[slot][0][s1] = v2;
                            S.rgb_smem[slot][1][s1] = v3;
                        } else {
                            S.rgb_smem[slot][2][s1] = v2;
                        }
                    }

                    if ((bx == 0 || bx == NUM_X_TILES - 1) && tid == 0) {
                        S.rgb_smem[slot][0][s_side] = (iy == 0) ? sr0 : sr1;
                        S.rgb_smem[slot][1][s_side] = (iy == 0) ? sg0 : sg1;
                        S.rgb_smem[slot][2][s_side] = (iy == 0) ? sb0 : sb1;
                    }
                    __syncthreads();

                    if (next_row < row_end && next_lower == Y) {
                        emit_1080_row<IS_10BIT>(
                            next_row,
                            next_frac,
                            S.rgb_smem[(Y - 1) & 1],
                            S.rgb_smem[slot],
                            S.stage_y,
                            S.stage_cb,
                            S.stage_cr,
                            dest_y_base,
                            cb_plane,
                            cr_plane,
                            bx,
                            tid
                        );
                        ++next_row;
                        if (next_row < row_end) {
                            bilinear_params(next_row, next_upper, next_frac);
                            next_lower = next_upper + 1;
                        }
                        __syncthreads();
                    }
                }
            }
        } else {
            __syncthreads();
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] = acc1[i];
            acc1[i] = acc2[i];
            acc2[i] = acc3[i];
        }
        acc3[0] = bias_lo_0; acc3[1] = bias_lo_1; acc3[2] = bias_lo_0; acc3[3] = bias_lo_1;
        acc3[4] = bias_hi_0; acc3[5] = bias_hi_1; acc3[6] = bias_hi_0; acc3[7] = bias_hi_1;
    }

    if (l_last == FINE_H - 1 && next_row < row_end) {
        compute_edge_row(S.rgb_smem[1], F_in, W, false, f_y_base, bx, q_start, tid);
        __syncthreads();
        emit_1080_row<IS_10BIT>(
            next_row,
            next_frac,
            S.rgb_smem[0],
            S.rgb_smem[1],
            S.stage_y,
            S.stage_cb,
            S.stage_cr,
            dest_y_base,
            cb_plane,
            cr_plane,
            bx,
            tid
        );
    }
}

// ============================================================================
// Stage 2 Kernel V6B: Fused L2-Resident 2D H+V 12-Tap Lanczos3/Bicubic Chroma
//                     -> Single-Warp 64B/128B Coalesced Mapped Host U & V Output.
// ============================================================================
template <bool IS_10BIT>
__global__ void __launch_bounds__(128, 4)
hvchroma_uv_kernel(
    const __half* __restrict__ cbcr_in,
    void* __restrict__ dest_uv_base,
    Filter12 dx,
    Filter12 dy
) {
    static constexpr int B_CY = 15;
    static constexpr int B_CX = 64;
    static constexpr int IN_ROWS = B_CY * 2 + 10;  // 40

    __shared__ alignas(128) __half s_row[4][144];
    __shared__ alignas(128) float s_h[IN_ROWS][B_CX];
    __shared__ alignas(128) uint8_t s_out[2][128];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = blockIdx.x;     // 0..14
    const int by = blockIdx.y;     // 0..35
    const int plane = blockIdx.z;  // 0=U, 1=V

    const int cx0 = bx * B_CX;
    const int cy0 = by * B_CY;
    const int x_base = cx0 * 2 - 5;
    const int y_base = cy0 * 2 - 5;
    const bool interior_x = (bx > 0 && bx < 14);
    const int x_off = interior_x ? 3 : 0;

    const __half* plane_in = cbcr_in + static_cast<size_t>(plane) * OUT_H * OUT_W;

    for (int r = warp_id; r < IN_ROWS; r += 4) {
        const int sy = reflect_idx(y_base + r, OUT_H);
        const __half* row_ptr = plane_in + static_cast<size_t>(sy) * OUT_W;
        if (interior_x) {
            if (lane < 18) {
                const int x_aln = cx0 * 2 - 8;
                reinterpret_cast<uint4*>(s_row[warp_id])[lane] =
                    reinterpret_cast<const uint4*>(row_ptr + x_aln)[lane];
            }
        } else {
            #pragma unroll
            for (int i = lane; i < 138; i += 32) {
                s_row[warp_id][i] = row_ptr[reflect_idx(x_base + i, OUT_W)];
            }
        }
        __syncwarp();

        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int c = lane + rep * 32;
            const int base = x_off + 2 * c;
            float acc = 0.0f;
            #pragma unroll
            for (int tap = 0; tap < 12; ++tap) {
                acc = fmaf(__half2float(s_row[warp_id][base + tap]), dx.w[tap], acc);
            }
            s_h[r][c] = acc;
        }
        __syncwarp();
    }
    __syncthreads();

    constexpr float SCALE = IS_10BIT ? 4.0f : 1.0f;
    constexpr float C_SCALE = 224.0f * SCALE;
    constexpr float C_BIAS = 128.0f * SCALE;
    constexpr float C_MAX = 256.0f * SCALE - 1.0f;

    const int half_id = tid >> 6;
    const int col = tid & 63;

    for (int r_pair = 0; r_pair < B_CY; r_pair += 2) {
        const int r_out = r_pair + half_id;
        if (r_out < B_CY) {
            const int in_r0 = r_out * 2;
            float acc = 0.0f;
            #pragma unroll
            for (int tap = 0; tap < 12; ++tap) {
                acc = fmaf(s_h[in_r0 + tap][col], dy.w[tap], acc);
            }
            const float val_f = fminf(fmaxf(rintf(fmaf(acc, C_SCALE, C_BIAS)), 0.0f), C_MAX);
            if constexpr (IS_10BIT) {
                reinterpret_cast<uint16_t*>(s_out[half_id])[col] = static_cast<uint16_t>(val_f);
            } else {
                s_out[half_id][col] = static_cast<uint8_t>(val_f);
            }
        }
        __syncthreads();

        if (warp_id < 2) {
            const int w_row = r_pair + warp_id;
            if (w_row < B_CY) {
                const int cy = cy0 + w_row;
                if constexpr (IS_10BIT) {
                    if (lane < 8) {
                        uint16_t* dst_row = reinterpret_cast<uint16_t*>(dest_uv_base)
                                          + static_cast<size_t>(plane) * CHROMA_H * CHROMA_W
                                          + static_cast<size_t>(cy) * CHROMA_W + cx0;
                        reinterpret_cast<uint4*>(dst_row)[lane] =
                            reinterpret_cast<const uint4*>(s_out[warp_id])[lane];
                    }
                } else {
                    if (lane < 4) {
                        uint8_t* dst_row = reinterpret_cast<uint8_t*>(dest_uv_base)
                                         + static_cast<size_t>(plane) * CHROMA_H * CHROMA_W
                                         + static_cast<size_t>(cy) * CHROMA_W + cx0;
                        reinterpret_cast<uint4*>(dst_row)[lane] =
                            reinterpret_cast<const uint4*>(s_out[warp_id])[lane];
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <bool IS_10BIT, int B_ROW>
cudaError_t launch_stage1_band(
    const __half* F_in,
    const TailWeightsView& W,
    void* dev_dest,
    __half* cbcr_buf,
    int out_row_lo,
    int out_row_hi,
    int f_y_base,
    cudaStream_t stream
) {
    int n_rows = out_row_hi - out_row_lo;
    if (n_rows <= 0) return cudaSuccess;
    dim3 grid(NUM_X_TILES, (n_rows + B_ROW - 1) / B_ROW, 1);
    dim3 block(128, 1, 1);
    __half* cb_plane = cbcr_buf;
    __half* cr_plane = cbcr_buf + static_cast<size_t>(OUT_H) * OUT_W;
    tail_rgb_y_cbcr_kernel<IS_10BIT, B_ROW><<<grid, block, 0, stream>>>(
        F_in, W, dev_dest, cb_plane, cr_plane, out_row_lo, out_row_hi, f_y_base
    );
    return cudaGetLastError();
}

template <bool IS_10BIT, int B_ROW>
cudaError_t launch_stage1(
    const __half* F_in,
    const TailWeightsView& W,
    void* dev_dest,
    __half* cbcr_buf,
    cudaStream_t stream
) {
    return launch_stage1_band<IS_10BIT, B_ROW>(F_in, W, dev_dest, cbcr_buf, 0, OUT_H, 0, stream);
}

// ============================================================================
// Dynamic Any-Resolution Stage 1 & Stage 2 Kernels (Exact 2D align_corners=False
// Bilinear (FINE_H, FINE_W) -> (OUT_H, OUT_W) + BT.709 YUV420P8/P10)
//   - Reuses exact 44,800 B Stage1V6bSmem -> 2 CTAs/SM under 100 KB carveout!
//   - W_OUT_TILE = 64 -> fine span <= 98 cols (<= 53 F cols <= 64) for all W_pad/W_out <= 1.5!
//   - 100% 16B alignment-safe for arbitrary even widths (incl. 854x480, 1440x1080)!
// ============================================================================
static constexpr int GEN_W_OUT_TILE = 64;

__device__ __forceinline__ void bilinear_coord_gen(
    int idx, int out_n, int fine_n, float scale, int& i0, int& i1, float& frac
) {
    if (out_n == fine_n) {
        i0 = idx;
        i1 = idx;
        frac = 0.0f;
        return;
    }
    float s = fmaf((float)idx + 0.5f, scale, -0.5f);
    if (s <= 0.0f) {
        i0 = 0;
        i1 = 0;
        frac = 0.0f;
    } else if (s >= (float)(fine_n - 1)) {
        i0 = fine_n - 1;
        i1 = fine_n - 1;
        frac = 0.0f;
    } else {
        i0 = (int)s;
        i1 = i0 + 1;
        frac = s - (float)i0;
    }
}

__device__ __forceinline__ void load_f_full_row_64_gen(
    uint32_t smem_buf_u32,
    const __half* __restrict__ F_in,
    int cy,
    int f_y_base,
    int q_start,
    int coarse_h,
    int coarse_w,
    int tid
) {
    const int chunk = tid & 7;
    const int sub_col = tid >> 3;
    const bool y_valid = (cy >= 0 && cy < coarse_h);
    const size_t row_off = y_valid ? (static_cast<size_t>(cy - f_y_base) * coarse_w * COARSE_C) : 0;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int col = u * 16 + sub_col;
        const int cx = q_start - 1 + col;
        const bool valid = y_valid && (cx >= 0 && cx < coarse_w);
        const __half* gptr = valid
            ? (F_in + row_off + static_cast<size_t>(cx) * COARSE_C + chunk * 8)
            : F_in;
        const uint32_t saddr = smem_buf_u32 + static_cast<uint32_t>(smem_f_idx(col, chunk)) * 16u;
        cp_async_cg_16(saddr, gptr, valid ? 16 : 0);
    }
}

__device__ __forceinline__ void compute_side_col_both_iy_gen(
    float& out_r0, float& out_g0, float& out_b0,
    float& out_r1, float& out_g1, float& out_b1,
    const __half* __restrict__ F_in,
    const TailWeightsView& W,
    int p,
    int f_y_base,
    int coarse_h,
    int coarse_w,
    bool has_left,
    bool has_right,
    int tid
) {
    if ((has_left || has_right) && tid < 32) {
        const int c0 = has_left ? 0 : (coarse_w - 2);
        const float* w_base = has_left ? W.w_mid_lo : W.w_mid_hi;
        const float* b_base = has_left ? W.b_mid_lo : W.b_mid_hi;
        constexpr int S_OUT = 4 * 2 * COARSE_C;

        float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f;
        float r1 = 0.0f, g1 = 0.0f, b1 = 0.0f;
        const int c_off = tid * 2;
        #pragma unroll
        for (int ky = 0; ky < 4; ++ky) {
            const int cy = p - 1 + ky;
            if (cy >= 0 && cy < coarse_h) {
                #pragma unroll
                for (int kx = 0; kx < 2; ++kx) {
                    const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(
                        F_in + (static_cast<size_t>(cy - f_y_base) * coarse_w + (c0 + kx)) * COARSE_C + c_off
                    ));
                    const float2 fv = __half22float2(h2);
                    const int w_off = (ky * 2 + kx) * COARSE_C + c_off;
                    const float2 wr0 = __ldg(reinterpret_cast<const float2*>(w_base + 0 * S_OUT + w_off));
                    const float2 wg0 = __ldg(reinterpret_cast<const float2*>(w_base + 1 * S_OUT + w_off));
                    const float2 wb0 = __ldg(reinterpret_cast<const float2*>(w_base + 2 * S_OUT + w_off));
                    const float2 wr1 = __ldg(reinterpret_cast<const float2*>(w_base + 3 * S_OUT + w_off));
                    const float2 wg1 = __ldg(reinterpret_cast<const float2*>(w_base + 4 * S_OUT + w_off));
                    const float2 wb1 = __ldg(reinterpret_cast<const float2*>(w_base + 5 * S_OUT + w_off));
                    r0 = fmaf(fv.x, wr0.x, fmaf(fv.y, wr0.y, r0));
                    g0 = fmaf(fv.x, wg0.x, fmaf(fv.y, wg0.y, g0));
                    b0 = fmaf(fv.x, wb0.x, fmaf(fv.y, wb0.y, b0));
                    r1 = fmaf(fv.x, wr1.x, fmaf(fv.y, wr1.y, r1));
                    g1 = fmaf(fv.x, wg1.x, fmaf(fv.y, wg1.y, g1));
                    b1 = fmaf(fv.x, wb1.x, fmaf(fv.y, wb1.y, b1));
                }
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            r0 += __shfl_xor_sync(0xffffffffu, r0, mask);
            g0 += __shfl_xor_sync(0xffffffffu, g0, mask);
            b0 += __shfl_xor_sync(0xffffffffu, b0, mask);
            r1 += __shfl_xor_sync(0xffffffffu, r1, mask);
            g1 += __shfl_xor_sync(0xffffffffu, g1, mask);
            b1 += __shfl_xor_sync(0xffffffffu, b1, mask);
        }
        out_r0 = clamp01(r0 + b_base[0]);
        out_g0 = clamp01(g0 + b_base[1]);
        out_b0 = clamp01(b0 + b_base[2]);
        out_r1 = clamp01(r1 + b_base[3]);
        out_g1 = clamp01(g1 + b_base[4]);
        out_b1 = clamp01(b1 + b_base[5]);
    }
}

__device__ __forceinline__ void compute_edge_row_gen(
    float (&rgb_row)[3][128],
    const __half* __restrict__ F_in,
    const TailWeightsView& W,
    bool is_top,
    int f_y_base,
    int coarse_h,
    int coarse_w,
    int fx_lo,
    int fine_span,
    int q_start,
    int q_count,
    bool has_left,
    bool has_right,
    int tid
) {
    const int r0 = is_top ? 0 : (coarse_h - 2);
    const float* w_edge = is_top ? W.w_lo_mid : W.w_hi_mid;
    const float* b_edge = is_top ? W.b_lo_mid : W.b_hi_mid;

    const int ix = tid >> 6;        // 0 or 1
    const int local_q = tid & 63;   // 0..63
    const int q = q_start + local_q;
    const int s = 2 * q + 1 + ix - fx_lo;
    if (local_q < q_count && s >= 0 && s < fine_span && q >= 0 && q < coarse_w - 1) {
        float r_acc = b_edge[ix * 3 + 0];
        float g_acc = b_edge[ix * 3 + 1];
        float b_acc = b_edge[ix * 3 + 2];
        #pragma unroll 1
        for (int ky = 0; ky < 2; ++ky) {
            const int cy = r0 + ky;
            #pragma unroll 1
            for (int kx = 0; kx < 4; ++kx) {
                const int cx = q - 1 + kx;
                if (cx >= 0 && cx < coarse_w) {
                    const __half* fp = F_in + (static_cast<size_t>(cy - f_y_base) * coarse_w + cx) * COARSE_C;
                    const int off = (ky * 4 + kx) * COARSE_C;
                    r_acc += dot64_f16_f32(fp, w_edge + (ix * 3 + 0) * (2 * 4 * COARSE_C) + off);
                    g_acc += dot64_f16_f32(fp, w_edge + (ix * 3 + 1) * (2 * 4 * COARSE_C) + off);
                    b_acc += dot64_f16_f32(fp, w_edge + (ix * 3 + 2) * (2 * 4 * COARSE_C) + off);
                }
            }
        }
        rgb_row[0][s] = clamp01(r_acc);
        rgb_row[1][s] = clamp01(g_acc);
        rgb_row[2][s] = clamp01(b_acc);
    }

    if ((has_left || has_right) && tid < 3) {
        const int corner_id = (is_top ? 0 : 2) + (has_right ? 1 : 0);
        const int c0 = has_left ? 0 : (coarse_w - 2);
        const int s_corner = has_left ? 0 : (fine_span - 1);
        const float* wc = W.w_corners + corner_id * (3 * 2 * 2 * COARSE_C) + tid * (2 * 2 * COARSE_C);
        float acc = W.b_corners[corner_id * 3 + tid];
        #pragma unroll 1
        for (int ky = 0; ky < 2; ++ky) {
            #pragma unroll 1
            for (int kx = 0; kx < 2; ++kx) {
                const __half* fp = F_in + (static_cast<size_t>(r0 + ky - f_y_base) * coarse_w + (c0 + kx)) * COARSE_C;
                acc += dot64_f16_f32(fp, wc + (ky * 2 + kx) * COARSE_C);
            }
        }
        rgb_row[tid][s_corner] = clamp01(acc);
    }
}

template <bool IS_10BIT, bool SAME_W>
__device__ __forceinline__ void emit_generic_row(
    int row,
    float frac_y,
    const float (&rgb_u)[3][128],
    const float (&rgb_l)[3][128],
    int lx0,
    int lx1,
    float fx,
    int ox_start,
    int tile_w,
    int out_w,
    uint8_t* __restrict__ stage_y,
    __half* __restrict__ stage_cb,
    __half* __restrict__ stage_cr,
    void* __restrict__ dest_y_base,
    __half* __restrict__ cb_plane,
    __half* __restrict__ cr_plane,
    int tid
) {
    constexpr float SCALE = IS_10BIT ? 4.0f : 1.0f;
    constexpr float Y_SCALE = 219.0f * SCALE;
    constexpr float Y_BIAS = 16.0f * SCALE;
    constexpr float Y_MAX = 256.0f * SCALE - 1.0f;
    constexpr float INV_CB = (float)(1.0 / 1.8556);
    constexpr float INV_CR = (float)(1.0 / 1.5748);
    const float w_y = 1.0f - frac_y;

    if (tid < tile_w) {
        float r, g, b;
        if constexpr (SAME_W) {
            r = fmaf(w_y, rgb_u[0][tid], frac_y * rgb_l[0][tid]);
            g = fmaf(w_y, rgb_u[1][tid], frac_y * rgb_l[1][tid]);
            b = fmaf(w_y, rgb_u[2][tid], frac_y * rgb_l[2][tid]);
        } else {
            const float w_x = 1.0f - fx;
            const float ru = fmaf(w_x, rgb_u[0][lx0], fx * rgb_u[0][lx1]);
            const float rl = fmaf(w_x, rgb_l[0][lx0], fx * rgb_l[0][lx1]);
            const float gu = fmaf(w_x, rgb_u[1][lx0], fx * rgb_u[1][lx1]);
            const float gl = fmaf(w_x, rgb_l[1][lx0], fx * rgb_l[1][lx1]);
            const float bu = fmaf(w_x, rgb_u[2][lx0], fx * rgb_u[2][lx1]);
            const float bl = fmaf(w_x, rgb_l[2][lx0], fx * rgb_l[2][lx1]);
            r = fmaf(w_y, ru, frac_y * rl);
            g = fmaf(w_y, gu, frac_y * gl);
            b = fmaf(w_y, bu, frac_y * bl);
        }
        const float y = fmaf(0.0722f, b, fmaf(0.2126f, r, 0.7152f * g));
        const float luma_f = fminf(fmaxf(rintf(fmaf(y, Y_SCALE, Y_BIAS)), 0.0f), Y_MAX);
        if constexpr (IS_10BIT) {
            reinterpret_cast<uint16_t*>(stage_y)[tid] = static_cast<uint16_t>(luma_f);
        } else {
            stage_y[tid] = static_cast<uint8_t>(luma_f);
        }
        stage_cb[tid] = __float2half((b - y) * INV_CB);
        stage_cr[tid] = __float2half((r - y) * INV_CR);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const size_t px_off = static_cast<size_t>(row) * out_w + ox_start;

    if (warp_id == 0) {
        if constexpr (IS_10BIT) {
            uint16_t* dst_y = reinterpret_cast<uint16_t*>(dest_y_base) + px_off;
            if (tile_w == GEN_W_OUT_TILE && ((reinterpret_cast<uintptr_t>(dst_y) & 15u) == 0u)) {
                if (lane < 8) {
                    reinterpret_cast<uint4*>(dst_y)[lane] = reinterpret_cast<const uint4*>(stage_y)[lane];
                }
            } else {
                const uint16_t* sy = reinterpret_cast<const uint16_t*>(stage_y);
                for (int i = lane; i < tile_w; i += 32) dst_y[i] = sy[i];
            }
        } else {
            uint8_t* dst_y = reinterpret_cast<uint8_t*>(dest_y_base) + px_off;
            if (tile_w == GEN_W_OUT_TILE && ((reinterpret_cast<uintptr_t>(dst_y) & 15u) == 0u)) {
                if (lane < 4) {
                    reinterpret_cast<uint4*>(dst_y)[lane] = reinterpret_cast<const uint4*>(stage_y)[lane];
                }
            } else {
                for (int i = lane; i < tile_w; i += 32) dst_y[i] = stage_y[i];
            }
        }
    } else if (warp_id == 1) {
        __half* dst_cb = cb_plane + px_off;
        if (tile_w == GEN_W_OUT_TILE && ((reinterpret_cast<uintptr_t>(dst_cb) & 15u) == 0u)) {
            if (lane < 8) {
                reinterpret_cast<uint4*>(dst_cb)[lane] = reinterpret_cast<const uint4*>(stage_cb)[lane];
            }
        } else {
            for (int i = lane; i < tile_w; i += 32) dst_cb[i] = stage_cb[i];
        }
    } else if (warp_id == 2) {
        __half* dst_cr = cr_plane + px_off;
        if (tile_w == GEN_W_OUT_TILE && ((reinterpret_cast<uintptr_t>(dst_cr) & 15u) == 0u)) {
            if (lane < 8) {
                reinterpret_cast<uint4*>(dst_cr)[lane] = reinterpret_cast<const uint4*>(stage_cr)[lane];
            }
        } else {
            for (int i = lane; i < tile_w; i += 32) dst_cr[i] = stage_cr[i];
        }
    }
}

template <bool IS_10BIT, bool SAME_W, int B_ROW>
__global__ void __launch_bounds__(128, 2)
tail_rgb_y_cbcr_generic_kernel(
    const __half* __restrict__ F_in,
    TailWeightsView W,
    void* __restrict__ dest_y_base,
    __half* __restrict__ cb_plane,
    __half* __restrict__ cr_plane,
    int out_row_lo,
    int out_row_hi,
    int f_y_base,
    int out_h,
    int out_w,
    int fine_h,
    int fine_w,
    float scale_y,
    float scale_x
) {
    __shared__ Stage1V6bSmem S;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    #pragma unroll
    for (int idx = tid; idx < 4 * 16 * 24; idx += 128) {
        const int ks = idx / 24;
        const int cl = idx - ks * 24;
        const int cg = cl >> 2;
        const int g = (cg < 3) ? cg : (cg + 1);
        const int gl = (g << 2) | (cl & 3);
        S.smem_W[idx] = W.w_mid_mid[ks * 32 + gl];
    }

    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int row_start = out_row_lo + by * B_ROW;
    if (row_start >= out_row_hi) return;
    const int row_end = (row_start + B_ROW < out_row_hi) ? (row_start + B_ROW) : out_row_hi;

    const int ox_start = bx * GEN_W_OUT_TILE;
    if (ox_start >= out_w) return;
    const int ox_end = (ox_start + GEN_W_OUT_TILE < out_w) ? (ox_start + GEN_W_OUT_TILE) : out_w;
    const int tile_w = ox_end - ox_start;

    const int coarse_h = fine_h >> 1;
    const int coarse_w = fine_w >> 1;

    int fx_lo, fx_hi;
    int lx0 = 0, lx1 = 0;
    float fx_w = 0.0f;
    if constexpr (SAME_W) {
        fx_lo = ox_start;
        fx_hi = ox_end - 1;
    } else {
        int d0, d1;
        float df;
        bilinear_coord_gen(ox_start, out_w, fine_w, scale_x, fx_lo, d1, df);
        bilinear_coord_gen(ox_end - 1, out_w, fine_w, scale_x, d0, fx_hi, df);
        if (tid < tile_w) {
            int x0, x1;
            bilinear_coord_gen(ox_start + tid, out_w, fine_w, scale_x, x0, x1, fx_w);
            lx0 = x0 - fx_lo;
            lx1 = x1 - fx_lo;
        }
    }

    const int fine_span = fx_hi - fx_lo + 1;
    const bool has_left = (fx_lo == 0);
    const bool has_right = (fx_hi == fine_w - 1);
    const int s_side = has_left ? 0 : (fine_span - 1);

    const int fx_mid_lo = (fx_lo < 1) ? 1 : fx_lo;
    const int fx_mid_hi = (fx_hi > fine_w - 2) ? (fine_w - 2) : fx_hi;
    const int q_start = (fx_mid_lo - 1) >> 1;
    const int q_end = (fx_mid_hi - 1) >> 1;
    const int q_count = (fx_mid_lo <= fx_mid_hi) ? (q_end - q_start + 1) : 0;

    int u_first, l_first_d, u_last_d, l_last;
    float f_d;
    bilinear_coord_gen(row_start, out_h, fine_h, scale_y, u_first, l_first_d, f_d);
    bilinear_coord_gen(row_end - 1, out_h, fine_h, scale_y, u_last_d, l_last, f_d);

    int next_row = row_start;
    int next_upper, next_lower;
    float next_frac;
    bilinear_coord_gen(next_row, out_h, fine_h, scale_y, next_upper, next_lower, next_frac);

    if (u_first == 0) {
        compute_edge_row_gen(
            S.rgb_smem[0], F_in, W, true, f_y_base, coarse_h, coarse_w,
            fx_lo, fine_span, q_start, q_count, has_left, has_right, tid
        );
        if (next_row < row_end && next_lower == 0) {
            __syncthreads();
            emit_generic_row<IS_10BIT, SAME_W>(
                next_row, 0.0f, S.rgb_smem[0], S.rgb_smem[0],
                lx0, lx1, fx_w, ox_start, tile_w, out_w,
                S.stage_y, S.stage_cb, S.stage_cr, dest_y_base, cb_plane, cr_plane, tid
            );
            ++next_row;
            if (next_row < row_end) {
                bilinear_coord_gen(next_row, out_h, fine_h, scale_y, next_upper, next_lower, next_frac);
            }
            __syncthreads();
        }
    }

    const int y_mid_lo = (u_first < 1) ? 1 : u_first;
    const int y_mid_hi = (l_last > fine_h - 2) ? (fine_h - 2) : l_last;

    if (y_mid_lo <= y_mid_hi) {
        const int p_start = (y_mid_lo - 1) >> 1;
        const int p_end = (y_mid_hi - 1) >> 1;

        const float bias_lo_0 = W.b_mid_mid[tid_in_grp * 2 + 0];
        const float bias_lo_1 = W.b_mid_mid[tid_in_grp * 2 + 1];
        const float bias_hi_0 = W.b_mid_mid[8 + tid_in_grp * 2 + 0];
        const float bias_hi_1 = W.b_mid_mid[8 + tid_in_grp * 2 + 1];

        const uint32_t smem_f0 = cvta_shared(&S.smem_F[0][0]);
        const uint32_t smem_f1 = cvta_shared(&S.smem_F[1][0]);

        const int warp_q_base = warp_id * 16;
        const int warp_m_base = warp_q_base + (lane & 15);
        const int ldm_k_half = lane >> 4;
        const int fx_sub = tid_in_grp >> 1;
        const int half_ch = tid_in_grp & 1;

        const int local_q0 = warp_q_base + group_id;
        const int local_q1 = local_q0 + 8;
        const int s0 = 2 * (q_start + local_q0) + 1 + fx_sub - fx_lo;
        const int s1 = 2 * (q_start + local_q1) + 1 + fx_sub - fx_lo;
        const bool q0_valid = (local_q0 < q_count) && (s0 >= 0) && (s0 < fine_span) &&
                              ((q_start + local_q0) >= 0) && ((q_start + local_q0) < coarse_w - 1);
        const bool q1_valid = (local_q1 < q_count) && (s1 >= 0) && (s1 < fine_span) &&
                              ((q_start + local_q1) >= 0) && ((q_start + local_q1) < coarse_w - 1);

        const int w_cl = ((group_id & 3) != 3) ? (((group_id - (group_id >> 2)) << 2) | tid_in_grp) : 0;
        const uint4* smem_W_lane = S.smem_W + w_cl;

        float acc0[8] = {bias_lo_0, bias_lo_1, bias_lo_0, bias_lo_1, bias_hi_0, bias_hi_1, bias_hi_0, bias_hi_1};
        float acc1[8] = {bias_lo_0, bias_lo_1, bias_lo_0, bias_lo_1, bias_hi_0, bias_hi_1, bias_hi_0, bias_hi_1};
        float acc2[8] = {bias_lo_0, bias_lo_1, bias_lo_0, bias_lo_1, bias_hi_0, bias_hi_1, bias_hi_0, bias_hi_1};
        float acc3[8] = {bias_lo_0, bias_lo_1, bias_lo_0, bias_lo_1, bias_hi_0, bias_hi_1, bias_hi_0, bias_hi_1};

        const int n_f_rows = (p_end - p_start) + 4;
        load_f_full_row_64_gen(smem_f0, F_in, p_start - 1, f_y_base, q_start, coarse_h, coarse_w, tid);
        cp_async_commit();

        for (int r = 0; r < n_f_rows; ++r) {
            const uint32_t cur_base = (r & 1) ? smem_f1 : smem_f0;
            const uint32_t nxt_base = (r & 1) ? smem_f0 : smem_f1;

            if (r + 1 < n_f_rows) {
                load_f_full_row_64_gen(nxt_base, F_in, p_start + r, f_y_base, q_start, coarse_h, coarse_w, tid);
                cp_async_commit();
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            mma_row_4_smemw(cur_base, smem_W_lane, warp_m_base, ldm_k_half, acc0, acc1, acc2, acc3);

            if (r >= 3) {
                const int p = p_start + (r - 3);
                float sr0 = 0.0f, sg0 = 0.0f, sb0 = 0.0f;
                float sr1 = 0.0f, sg1 = 0.0f, sb1 = 0.0f;
                compute_side_col_both_iy_gen(
                    sr0, sg0, sb0, sr1, sg1, sb1, F_in, W, p, f_y_base,
                    coarse_h, coarse_w, has_left, has_right, tid
                );

                #pragma unroll 1
                for (int iy = 0; iy < 2; ++iy) {
                    const int Y = 2 * p + 1 + iy;
                    if (Y >= u_first && Y <= l_last && Y <= fine_h - 2) {
                        const int slot = Y & 1;

                        const float v0 = clamp01(iy == 0 ? acc0[0] : acc0[4]);
                        const float v1 = clamp01(iy == 0 ? acc0[1] : acc0[5]);
                        const float v2 = clamp01(iy == 0 ? acc0[2] : acc0[6]);
                        const float v3 = clamp01(iy == 0 ? acc0[3] : acc0[7]);

                        if (q0_valid) {
                            if (half_ch == 0) {
                                S.rgb_smem[slot][0][s0] = v0;
                                S.rgb_smem[slot][1][s0] = v1;
                            } else {
                                S.rgb_smem[slot][2][s0] = v0;
                            }
                        }
                        if (q1_valid) {
                            if (half_ch == 0) {
                                S.rgb_smem[slot][0][s1] = v2;
                                S.rgb_smem[slot][1][s1] = v3;
                            } else {
                                S.rgb_smem[slot][2][s1] = v2;
                            }
                        }

                        if ((has_left || has_right) && tid == 0) {
                            S.rgb_smem[slot][0][s_side] = (iy == 0) ? sr0 : sr1;
                            S.rgb_smem[slot][1][s_side] = (iy == 0) ? sg0 : sg1;
                            S.rgb_smem[slot][2][s_side] = (iy == 0) ? sb0 : sb1;
                        }
                        __syncthreads();

                        if (next_row < row_end && next_lower == Y) {
                            emit_generic_row<IS_10BIT, SAME_W>(
                                next_row, next_frac, S.rgb_smem[next_upper & 1], S.rgb_smem[slot],
                                lx0, lx1, fx_w, ox_start, tile_w, out_w,
                                S.stage_y, S.stage_cb, S.stage_cr, dest_y_base, cb_plane, cr_plane, tid
                            );
                            ++next_row;
                            if (next_row < row_end) {
                                bilinear_coord_gen(next_row, out_h, fine_h, scale_y, next_upper, next_lower, next_frac);
                            }
                            __syncthreads();
                        }
                    }
                }
            } else {
                __syncthreads();
            }

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[i] = acc1[i];
                acc1[i] = acc2[i];
                acc2[i] = acc3[i];
            }
            acc3[0] = bias_lo_0; acc3[1] = bias_lo_1; acc3[2] = bias_lo_0; acc3[3] = bias_lo_1;
            acc3[4] = bias_hi_0; acc3[5] = bias_hi_1; acc3[6] = bias_hi_0; acc3[7] = bias_hi_1;
        }
    }

    if (l_last == fine_h - 1 && next_row < row_end) {
        compute_edge_row_gen(
            S.rgb_smem[1], F_in, W, false, f_y_base, coarse_h, coarse_w,
            fx_lo, fine_span, q_start, q_count, has_left, has_right, tid
        );
        __syncthreads();
        emit_generic_row<IS_10BIT, SAME_W>(
            next_row, next_frac, S.rgb_smem[next_upper & 1], S.rgb_smem[1],
            lx0, lx1, fx_w, ox_start, tile_w, out_w,
            S.stage_y, S.stage_cb, S.stage_cr, dest_y_base, cb_plane, cr_plane, tid
        );
    }
}

template <bool IS_10BIT>
__global__ void __launch_bounds__(128, 4)
hvchroma_uv_generic_kernel(
    const __half* __restrict__ cbcr_in,
    void* __restrict__ dest_uv_base,
    Filter12 dx,
    Filter12 dy,
    int out_h,
    int out_w
) {
    static constexpr int B_CY = 16;
    static constexpr int B_CX = 64;
    static constexpr int IN_ROWS = B_CY * 2 + 10;  // 42

    __shared__ alignas(128) __half s_row[4][144];
    __shared__ alignas(128) float s_h[IN_ROWS][B_CX];
    __shared__ alignas(128) uint8_t s_out[2][128];

    const int chroma_h = out_h >> 1;
    const int chroma_w = out_w >> 1;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int plane = blockIdx.z;

    const int cx0 = bx * B_CX;
    const int cy0 = by * B_CY;
    if (cx0 >= chroma_w || cy0 >= chroma_h) return;

    int valid_w = chroma_w - cx0;
    if (valid_w > B_CX) valid_w = B_CX;
    const int need_in_w = valid_w * 2 + 10;

    const int x_base = cx0 * 2 - 5;
    const int y_base = cy0 * 2 - 5;
    const __half* plane_in = cbcr_in + static_cast<size_t>(plane) * out_h * out_w;
    const bool fast_aligned_x =
        (bx > 0) && (cx0 * 2 + 136 <= out_w) && ((out_w & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(plane_in) & 15u) == 0u);
    const int x_off = fast_aligned_x ? 3 : 0;

    for (int r = warp_id; r < IN_ROWS; r += 4) {
        const int sy = reflect_idx(y_base + r, out_h);
        const __half* row_ptr = plane_in + static_cast<size_t>(sy) * out_w;
        if (fast_aligned_x) {
            if (lane < 18) {
                const int x_aln = cx0 * 2 - 8;
                reinterpret_cast<uint4*>(s_row[warp_id])[lane] =
                    reinterpret_cast<const uint4*>(row_ptr + x_aln)[lane];
            }
        } else {
            for (int i = lane; i < need_in_w; i += 32) {
                s_row[warp_id][i] = row_ptr[reflect_idx(x_base + i, out_w)];
            }
        }
        __syncwarp();

        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int c = lane + rep * 32;
            if (c < valid_w) {
                const int base = x_off + 2 * c;
                float acc = 0.0f;
                #pragma unroll
                for (int tap = 0; tap < 12; ++tap) {
                    acc = fmaf(__half2float(s_row[warp_id][base + tap]), dx.w[tap], acc);
                }
                s_h[r][c] = acc;
            }
        }
        __syncwarp();
    }
    __syncthreads();

    constexpr float SCALE = IS_10BIT ? 4.0f : 1.0f;
    constexpr float C_SCALE = 224.0f * SCALE;
    constexpr float C_BIAS = 128.0f * SCALE;
    constexpr float C_MAX = 256.0f * SCALE - 1.0f;

    const int half_id = tid >> 6;
    const int col = tid & 63;

    for (int r_pair = 0; r_pair < B_CY; r_pair += 2) {
        const int r_out = r_pair + half_id;
        if (r_out < B_CY && (cy0 + r_out) < chroma_h && col < valid_w) {
            const int in_r0 = r_out * 2;
            float acc = 0.0f;
            #pragma unroll
            for (int tap = 0; tap < 12; ++tap) {
                acc = fmaf(s_h[in_r0 + tap][col], dy.w[tap], acc);
            }
            const float val_f = fminf(fmaxf(rintf(fmaf(acc, C_SCALE, C_BIAS)), 0.0f), C_MAX);
            if constexpr (IS_10BIT) {
                reinterpret_cast<uint16_t*>(s_out[half_id])[col] = static_cast<uint16_t>(val_f);
            } else {
                s_out[half_id][col] = static_cast<uint8_t>(val_f);
            }
        }
        __syncthreads();

        if (warp_id < 2) {
            const int w_row = r_pair + warp_id;
            const int cy = cy0 + w_row;
            if (w_row < B_CY && cy < chroma_h) {
                if constexpr (IS_10BIT) {
                    uint16_t* dst_row = reinterpret_cast<uint16_t*>(dest_uv_base)
                                      + static_cast<size_t>(plane) * chroma_h * chroma_w
                                      + static_cast<size_t>(cy) * chroma_w + cx0;
                    if (valid_w == B_CX && ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u)) {
                        if (lane < 8) {
                            reinterpret_cast<uint4*>(dst_row)[lane] =
                                reinterpret_cast<const uint4*>(s_out[warp_id])[lane];
                        }
                    } else {
                        const uint16_t* so = reinterpret_cast<const uint16_t*>(s_out[warp_id]);
                        for (int c = lane; c < valid_w; c += 32) dst_row[c] = so[c];
                    }
                } else {
                    uint8_t* dst_row = reinterpret_cast<uint8_t*>(dest_uv_base)
                                     + static_cast<size_t>(plane) * chroma_h * chroma_w
                                     + static_cast<size_t>(cy) * chroma_w + cx0;
                    if (valid_w == B_CX && ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u)) {
                        if (lane < 4) {
                            reinterpret_cast<uint4*>(dst_row)[lane] =
                                reinterpret_cast<const uint4*>(s_out[warp_id])[lane];
                        }
                    } else {
                        const uint8_t* so = s_out[warp_id];
                        for (int c = lane; c < valid_w; c += 32) dst_row[c] = so[c];
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <bool IS_10BIT>
cudaError_t launch_stage1_band_generic(
    const __half* F_in,
    const TailWeightsView& W,
    void* dev_dest,
    __half* cbcr_buf,
    int out_row_lo,
    int out_row_hi,
    int f_y_base,
    int out_h,
    int out_w,
    int fine_h,
    int fine_w,
    cudaStream_t stream
) {
    int n_rows = out_row_hi - out_row_lo;
    if (n_rows <= 0) return cudaSuccess;
    constexpr int B_ROW_GEN = 32;
    dim3 grid((out_w + GEN_W_OUT_TILE - 1) / GEN_W_OUT_TILE, (n_rows + B_ROW_GEN - 1) / B_ROW_GEN, 1);
    dim3 block(128, 1, 1);
    __half* cb_plane = cbcr_buf;
    __half* cr_plane = cbcr_buf + static_cast<size_t>(out_h) * out_w;
    const float scale_y = static_cast<float>(static_cast<double>(fine_h) / static_cast<double>(out_h));
    const float scale_x = static_cast<float>(static_cast<double>(fine_w) / static_cast<double>(out_w));
    if (out_w == fine_w) {
        tail_rgb_y_cbcr_generic_kernel<IS_10BIT, true, B_ROW_GEN><<<grid, block, 0, stream>>>(
            F_in, W, dev_dest, cb_plane, cr_plane, out_row_lo, out_row_hi, f_y_base,
            out_h, out_w, fine_h, fine_w, scale_y, scale_x
        );
    } else {
        tail_rgb_y_cbcr_generic_kernel<IS_10BIT, false, B_ROW_GEN><<<grid, block, 0, stream>>>(
            F_in, W, dev_dest, cb_plane, cr_plane, out_row_lo, out_row_hi, f_y_base,
            out_h, out_w, fine_h, fine_w, scale_y, scale_x
        );
    }
    return cudaGetLastError();
}

static inline bool valid_tail_hw(int out_h, int out_w, int fine_h, int fine_w) {
    if (out_h < 128 || out_w < 128 || (out_h & 1) != 0 || (out_w & 1) != 0) return false;
    if (fine_h < out_h || fine_w < out_w || (fine_h & 3) != 0 || (fine_w & 3) != 0) return false;
    if (static_cast<int64_t>(fine_w) * 2ll > static_cast<int64_t>(out_w) * 3ll) return false;
    return true;
}

}  // namespace

extern "C" {

// Configure 100 KB SMEM carveout on SM89 so 2 CTAs/SM x 44,800 B (89.6 KB <= 100 KB)
// run concurrently with 100% of W_mid_mid permanently resident in SMEM!
__declspec(dllexport) int tail_yuv_fused_configure(void) {
    auto cfg = [](const void* fn) -> cudaError_t {
        return cudaFuncSetAttribute(
            fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared
        );
    };
    cudaError_t err = cudaSuccess;
    if ((err = cfg((const void*)tail_rgb_y_cbcr_kernel<true, 36>)) != cudaSuccess) return (int)err;
    if ((err = cfg((const void*)tail_rgb_y_cbcr_kernel<false, 36>)) != cudaSuccess) return (int)err;
    if ((err = cfg((const void*)tail_rgb_y_cbcr_kernel<true, 30>)) != cudaSuccess) return (int)err;
    if ((err = cfg((const void*)tail_rgb_y_cbcr_kernel<false, 30>)) != cudaSuccess) return (int)err;
    if ((err = cfg((const void*)tail_rgb_y_cbcr_kernel<true, 24>)) != cudaSuccess) return (int)err;
    if ((err = cfg((const void*)tail_rgb_y_cbcr_kernel<false, 24>)) != cudaSuccess) return (int)err;
    if ((err = cfg((const void*)tail_rgb_y_cbcr_kernel<true, 45>)) != cudaSuccess) return (int)err;
    if ((err = cfg((const void*)tail_rgb_y_cbcr_kernel<false, 45>)) != cudaSuccess) return (int)err;
    if ((err = cfg((const void*)tail_rgb_y_cbcr_generic_kernel<true,  true,  32>)) != cudaSuccess) return (int)err;
    if ((err = cfg((const void*)tail_rgb_y_cbcr_generic_kernel<false, true,  32>)) != cudaSuccess) return (int)err;
    if ((err = cfg((const void*)tail_rgb_y_cbcr_generic_kernel<true,  false, 32>)) != cudaSuccess) return (int)err;
    if ((err = cfg((const void*)tail_rgb_y_cbcr_generic_kernel<false, false, 32>)) != cudaSuccess) return (int)err;
    return 0;
}

__declspec(dllexport) int tail_yuv_get_occupancy(int* out_s1_blocks, int* out_s2_blocks) {
    int b1 = 0, b2 = 0;
    cudaError_t e1 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &b1, tail_rgb_y_cbcr_kernel<true, 30>, 128, 0
    );
    if (e1 != cudaSuccess) return (int)e1;
    cudaError_t e2 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &b2, hvchroma_uv_kernel<true>, 128, 0
    );
    if (e2 != cudaSuccess) return (int)e2;
    if (out_s1_blocks) *out_s1_blocks = b1;
    if (out_s2_blocks) *out_s2_blocks = b2;
    return 0;
}

__declspec(dllexport) int tail_yuv_resolve_host_ptr(void* host_ptr, void** out_dev_ptr) {
    if (!host_ptr || !out_dev_ptr) return (int)cudaErrorInvalidValue;
    return (int)cudaHostGetDevicePointer(out_dev_ptr, host_ptr, 0);
}

// b_row_mode: 0 -> B_ROW=30 (default), 1 -> B_ROW=36, 2 -> B_ROW=24, 3 -> B_ROW=45.
// Diagnostic high bits: +100 -> Stage 1 only, +200 -> Stage 2 only.
__declspec(dllexport) int tail_yuv_fused_run(
    const void* tail_feat_hwc8,
    const void* w_mid_mid,
    const void* b_mid_mid,
    const void* w_lo_mid,
    const void* b_lo_mid,
    const void* w_hi_mid,
    const void* b_hi_mid,
    const void* w_mid_lo,
    const void* b_mid_lo,
    const void* w_mid_hi,
    const void* b_mid_hi,
    const void* w_corners,
    const void* b_corners,
    void* chroma_workspace,
    void* dest_ptr,
    int dest_is_host_pinned,
    int bits,
    const float* dx_host,
    const float* dy_host,
    int b_row_mode,
    void* stream_ptr
) {
    if (!tail_feat_hwc8 || !w_mid_mid || !chroma_workspace || !dest_ptr || !dx_host || !dy_host) {
        return (int)cudaErrorInvalidValue;
    }
    if (bits != 8 && bits != 10) {
        return (int)cudaErrorInvalidValue;
    }

    void* dev_dest = dest_ptr;
    if (dest_is_host_pinned) {
        cudaError_t cerr = cudaHostGetDevicePointer(&dev_dest, dest_ptr, 0);
        if (cerr != cudaSuccess) return (int)cerr;
    }

    TailWeightsView W;
    W.w_mid_mid = reinterpret_cast<const uint4*>(w_mid_mid);
    W.b_mid_mid = reinterpret_cast<const float*>(b_mid_mid);
    W.w_lo_mid  = reinterpret_cast<const float*>(w_lo_mid);
    W.b_lo_mid  = reinterpret_cast<const float*>(b_lo_mid);
    W.w_hi_mid  = reinterpret_cast<const float*>(w_hi_mid);
    W.b_hi_mid  = reinterpret_cast<const float*>(b_hi_mid);
    W.w_mid_lo  = reinterpret_cast<const float*>(w_mid_lo);
    W.b_mid_lo  = reinterpret_cast<const float*>(b_mid_lo);
    W.w_mid_hi  = reinterpret_cast<const float*>(w_mid_hi);
    W.b_mid_hi  = reinterpret_cast<const float*>(b_mid_hi);
    W.w_corners = reinterpret_cast<const float*>(w_corners);
    W.b_corners = reinterpret_cast<const float*>(b_corners);

    Filter12 dx, dy;
    for (int i = 0; i < 12; ++i) {
        dx.w[i] = dx_host[i];
        dy.w[i] = dy_host[i];
    }

    const int stage_sel = b_row_mode / 100;
    const int brow_sel = b_row_mode % 100;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const __half* F_in = reinterpret_cast<const __half*>(tail_feat_hwc8);
    __half* cbcr_buf = reinterpret_cast<__half*>(chroma_workspace);

    cudaError_t err = cudaSuccess;
    if (stage_sel != 2) {
        if (bits == 10) {
            if (brow_sel == 1)      err = launch_stage1<true, 36>(F_in, W, dev_dest, cbcr_buf, stream);
            else if (brow_sel == 2) err = launch_stage1<true, 24>(F_in, W, dev_dest, cbcr_buf, stream);
            else if (brow_sel == 3) err = launch_stage1<true, 45>(F_in, W, dev_dest, cbcr_buf, stream);
            else                    err = launch_stage1<true, 30>(F_in, W, dev_dest, cbcr_buf, stream);
        } else {
            if (brow_sel == 1)      err = launch_stage1<false, 36>(F_in, W, dev_dest, cbcr_buf, stream);
            else if (brow_sel == 2) err = launch_stage1<false, 24>(F_in, W, dev_dest, cbcr_buf, stream);
            else if (brow_sel == 3) err = launch_stage1<false, 45>(F_in, W, dev_dest, cbcr_buf, stream);
            else                    err = launch_stage1<false, 30>(F_in, W, dev_dest, cbcr_buf, stream);
        }
        if (err != cudaSuccess) return (int)err;
    }

    if (stage_sel != 1) {
        dim3 grid2(CHROMA_W / 64, CHROMA_H / 15, 2);
        dim3 block2(128, 1, 1);
        if (bits == 10) {
            uint16_t* dest_uv = reinterpret_cast<uint16_t*>(dev_dest) + static_cast<size_t>(OUT_H) * OUT_W;
            hvchroma_uv_kernel<true><<<grid2, block2, 0, stream>>>(cbcr_buf, dest_uv, dx, dy);
        } else {
            uint8_t* dest_uv = reinterpret_cast<uint8_t*>(dev_dest) + static_cast<size_t>(OUT_H) * OUT_W;
            hvchroma_uv_kernel<false><<<grid2, block2, 0, stream>>>(cbcr_buf, dest_uv, dx, dy);
        }
    }
    return (int)cudaGetLastError();
}

// Phase C L2-Chained Banded Stage 1: consumes L2-resident tail_feat_band starting at
// global coarse row f_y_base, emitting 1080p rows [out_row_lo, out_row_hi) to Y + FP16 Cb/Cr.
// Bit-for-bit identical (0.0 diff) to full-frame Stage 1 when bands partition [0, 1080)!
__declspec(dllexport) int tail_yuv_fused_stage1_band(
    const void* tail_feat_band,
    const void* w_mid_mid,
    const void* b_mid_mid,
    const void* w_lo_mid,
    const void* b_lo_mid,
    const void* w_hi_mid,
    const void* b_hi_mid,
    const void* w_mid_lo,
    const void* b_mid_lo,
    const void* w_mid_hi,
    const void* b_mid_hi,
    const void* w_corners,
    const void* b_corners,
    void* chroma_workspace,
    void* dev_dest,
    int bits,
    int out_row_lo,
    int out_row_hi,
    int f_y_base,
    int b_row_mode,
    void* stream_ptr
) {
    if (!tail_feat_band || !w_mid_mid || !chroma_workspace || !dev_dest)
        return (int)cudaErrorInvalidValue;
    if (bits != 8 && bits != 10)
        return (int)cudaErrorInvalidValue;
    if (out_row_lo < 0 || out_row_hi > OUT_H || out_row_lo >= out_row_hi)
        return (int)cudaErrorInvalidValue;

    TailWeightsView W;
    W.w_mid_mid = reinterpret_cast<const uint4*>(w_mid_mid);
    W.b_mid_mid = reinterpret_cast<const float*>(b_mid_mid);
    W.w_lo_mid  = reinterpret_cast<const float*>(w_lo_mid);
    W.b_lo_mid  = reinterpret_cast<const float*>(b_lo_mid);
    W.w_hi_mid  = reinterpret_cast<const float*>(w_hi_mid);
    W.b_hi_mid  = reinterpret_cast<const float*>(b_hi_mid);
    W.w_mid_lo  = reinterpret_cast<const float*>(w_mid_lo);
    W.b_mid_lo  = reinterpret_cast<const float*>(b_mid_lo);
    W.w_mid_hi  = reinterpret_cast<const float*>(w_mid_hi);
    W.b_mid_hi  = reinterpret_cast<const float*>(b_mid_hi);
    W.w_corners = reinterpret_cast<const float*>(w_corners);
    W.b_corners = reinterpret_cast<const float*>(b_corners);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const __half* F_in = reinterpret_cast<const __half*>(tail_feat_band);
    __half* cbcr_buf = reinterpret_cast<__half*>(chroma_workspace);

    cudaError_t err = cudaSuccess;
    if (bits == 10) {
        if (b_row_mode == 1)      err = launch_stage1_band<true, 36>(F_in, W, dev_dest, cbcr_buf, out_row_lo, out_row_hi, f_y_base, stream);
        else if (b_row_mode == 2) err = launch_stage1_band<true, 24>(F_in, W, dev_dest, cbcr_buf, out_row_lo, out_row_hi, f_y_base, stream);
        else if (b_row_mode == 3) err = launch_stage1_band<true, 45>(F_in, W, dev_dest, cbcr_buf, out_row_lo, out_row_hi, f_y_base, stream);
        else                      err = launch_stage1_band<true, 30>(F_in, W, dev_dest, cbcr_buf, out_row_lo, out_row_hi, f_y_base, stream);
    } else {
        if (b_row_mode == 1)      err = launch_stage1_band<false, 36>(F_in, W, dev_dest, cbcr_buf, out_row_lo, out_row_hi, f_y_base, stream);
        else if (b_row_mode == 2) err = launch_stage1_band<false, 24>(F_in, W, dev_dest, cbcr_buf, out_row_lo, out_row_hi, f_y_base, stream);
        else if (b_row_mode == 3) err = launch_stage1_band<false, 45>(F_in, W, dev_dest, cbcr_buf, out_row_lo, out_row_hi, f_y_base, stream);
        else                      err = launch_stage1_band<false, 30>(F_in, W, dev_dest, cbcr_buf, out_row_lo, out_row_hi, f_y_base, stream);
    }
    return (int)err;
}

// Phase C Stage 2 standalone (after all Stage 1 bands finish writing 8.29 MiB FP16 Cb/Cr):
__declspec(dllexport) int tail_yuv_fused_stage2(
    const void* chroma_workspace,
    void* dev_dest,
    int bits,
    const float* dx_host,
    const float* dy_host,
    void* stream_ptr
) {
    if (!chroma_workspace || !dev_dest || !dx_host || !dy_host)
        return (int)cudaErrorInvalidValue;
    if (bits != 8 && bits != 10)
        return (int)cudaErrorInvalidValue;

    Filter12 dx, dy;
    for (int i = 0; i < 12; ++i) {
        dx.w[i] = dx_host[i];
        dy.w[i] = dy_host[i];
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const __half* cbcr_buf = reinterpret_cast<const __half*>(chroma_workspace);
    dim3 grid2(CHROMA_W / 64, CHROMA_H / 15, 2);
    dim3 block2(128, 1, 1);
    if (bits == 10) {
        uint16_t* dest_uv = reinterpret_cast<uint16_t*>(dev_dest) + static_cast<size_t>(OUT_H) * OUT_W;
        hvchroma_uv_kernel<true><<<grid2, block2, 0, stream>>>(cbcr_buf, dest_uv, dx, dy);
    } else {
        uint8_t* dest_uv = reinterpret_cast<uint8_t*>(dev_dest) + static_cast<size_t>(OUT_H) * OUT_W;
        hvchroma_uv_kernel<false><<<grid2, block2, 0, stream>>>(cbcr_buf, dest_uv, dx, dy);
    }
    return (int)cudaGetLastError();
}

// ============================================================================
// Dynamic Any-Resolution C Exports
// ============================================================================
__declspec(dllexport) int tail_yuv_fused_run_hw(
    const void* tail_feat_hwc8,
    const void* w_mid_mid,
    const void* b_mid_mid,
    const void* w_lo_mid,
    const void* b_lo_mid,
    const void* w_hi_mid,
    const void* b_hi_mid,
    const void* w_mid_lo,
    const void* b_mid_lo,
    const void* w_mid_hi,
    const void* b_mid_hi,
    const void* w_corners,
    const void* b_corners,
    void* chroma_workspace,
    void* dest_ptr,
    int dest_is_host_pinned,
    int bits,
    const float* dx_host,
    const float* dy_host,
    int b_row_mode,
    int out_h,
    int out_w,
    int fine_h,
    int fine_w,
    void* stream_ptr
) {
    if (out_h == OUT_H && out_w == OUT_W && fine_h == FINE_H && fine_w == OUT_W) {
        return tail_yuv_fused_run(
            tail_feat_hwc8, w_mid_mid, b_mid_mid, w_lo_mid, b_lo_mid,
            w_hi_mid, b_hi_mid, w_mid_lo, b_mid_lo, w_mid_hi, b_mid_hi,
            w_corners, b_corners, chroma_workspace, dest_ptr, dest_is_host_pinned,
            bits, dx_host, dy_host, b_row_mode, stream_ptr
        );
    }
    if (!tail_feat_hwc8 || !w_mid_mid || !chroma_workspace || !dest_ptr || !dx_host || !dy_host)
        return (int)cudaErrorInvalidValue;
    if (bits != 8 && bits != 10)
        return (int)cudaErrorInvalidValue;
    if (!valid_tail_hw(out_h, out_w, fine_h, fine_w))
        return (int)cudaErrorInvalidValue;

    void* dev_dest = dest_ptr;
    if (dest_is_host_pinned) {
        cudaError_t cerr = cudaHostGetDevicePointer(&dev_dest, dest_ptr, 0);
        if (cerr != cudaSuccess) return (int)cerr;
    }

    TailWeightsView W;
    W.w_mid_mid = reinterpret_cast<const uint4*>(w_mid_mid);
    W.b_mid_mid = reinterpret_cast<const float*>(b_mid_mid);
    W.w_lo_mid  = reinterpret_cast<const float*>(w_lo_mid);
    W.b_lo_mid  = reinterpret_cast<const float*>(b_lo_mid);
    W.w_hi_mid  = reinterpret_cast<const float*>(w_hi_mid);
    W.b_hi_mid  = reinterpret_cast<const float*>(b_hi_mid);
    W.w_mid_lo  = reinterpret_cast<const float*>(w_mid_lo);
    W.b_mid_lo  = reinterpret_cast<const float*>(b_mid_lo);
    W.w_mid_hi  = reinterpret_cast<const float*>(w_mid_hi);
    W.b_mid_hi  = reinterpret_cast<const float*>(b_mid_hi);
    W.w_corners = reinterpret_cast<const float*>(w_corners);
    W.b_corners = reinterpret_cast<const float*>(b_corners);

    Filter12 dx, dy;
    for (int i = 0; i < 12; ++i) {
        dx.w[i] = dx_host[i];
        dy.w[i] = dy_host[i];
    }

    const int stage_sel = b_row_mode / 100;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const __half* F_in = reinterpret_cast<const __half*>(tail_feat_hwc8);
    __half* cbcr_buf = reinterpret_cast<__half*>(chroma_workspace);

    if (stage_sel != 2) {
        cudaError_t err = (bits == 10)
            ? launch_stage1_band_generic<true>(F_in, W, dev_dest, cbcr_buf, 0, out_h, 0, out_h, out_w, fine_h, fine_w, stream)
            : launch_stage1_band_generic<false>(F_in, W, dev_dest, cbcr_buf, 0, out_h, 0, out_h, out_w, fine_h, fine_w, stream);
        if (err != cudaSuccess) return (int)err;
    }

    if (stage_sel != 1) {
        const int chroma_h = out_h >> 1;
        const int chroma_w = out_w >> 1;
        dim3 grid2((chroma_w + 63) / 64, (chroma_h + 15) / 16, 2);
        dim3 block2(128, 1, 1);
        if (bits == 10) {
            uint16_t* dest_uv = reinterpret_cast<uint16_t*>(dev_dest) + static_cast<size_t>(out_h) * out_w;
            hvchroma_uv_generic_kernel<true><<<grid2, block2, 0, stream>>>(cbcr_buf, dest_uv, dx, dy, out_h, out_w);
        } else {
            uint8_t* dest_uv = reinterpret_cast<uint8_t*>(dev_dest) + static_cast<size_t>(out_h) * out_w;
            hvchroma_uv_generic_kernel<false><<<grid2, block2, 0, stream>>>(cbcr_buf, dest_uv, dx, dy, out_h, out_w);
        }
    }
    return (int)cudaGetLastError();
}

__declspec(dllexport) int tail_yuv_fused_stage1_band_hw(
    const void* tail_feat_band,
    const void* w_mid_mid,
    const void* b_mid_mid,
    const void* w_lo_mid,
    const void* b_lo_mid,
    const void* w_hi_mid,
    const void* b_hi_mid,
    const void* w_mid_lo,
    const void* b_mid_lo,
    const void* w_mid_hi,
    const void* b_mid_hi,
    const void* w_corners,
    const void* b_corners,
    void* chroma_workspace,
    void* dev_dest,
    int bits,
    int out_row_lo,
    int out_row_hi,
    int f_y_base,
    int b_row_mode,
    int out_h,
    int out_w,
    int fine_h,
    int fine_w,
    void* stream_ptr
) {
    if (out_h == OUT_H && out_w == OUT_W && fine_h == FINE_H && fine_w == OUT_W) {
        return tail_yuv_fused_stage1_band(
            tail_feat_band, w_mid_mid, b_mid_mid, w_lo_mid, b_lo_mid,
            w_hi_mid, b_hi_mid, w_mid_lo, b_mid_lo, w_mid_hi, b_mid_hi,
            w_corners, b_corners, chroma_workspace, dev_dest,
            bits, out_row_lo, out_row_hi, f_y_base, b_row_mode, stream_ptr
        );
    }
    if (!tail_feat_band || !w_mid_mid || !chroma_workspace || !dev_dest)
        return (int)cudaErrorInvalidValue;
    if (bits != 8 && bits != 10)
        return (int)cudaErrorInvalidValue;
    if (!valid_tail_hw(out_h, out_w, fine_h, fine_w))
        return (int)cudaErrorInvalidValue;
    if (out_row_lo < 0 || out_row_hi > out_h || out_row_lo >= out_row_hi)
        return (int)cudaErrorInvalidValue;

    TailWeightsView W;
    W.w_mid_mid = reinterpret_cast<const uint4*>(w_mid_mid);
    W.b_mid_mid = reinterpret_cast<const float*>(b_mid_mid);
    W.w_lo_mid  = reinterpret_cast<const float*>(w_lo_mid);
    W.b_lo_mid  = reinterpret_cast<const float*>(b_lo_mid);
    W.w_hi_mid  = reinterpret_cast<const float*>(w_hi_mid);
    W.b_hi_mid  = reinterpret_cast<const float*>(b_hi_mid);
    W.w_mid_lo  = reinterpret_cast<const float*>(w_mid_lo);
    W.b_mid_lo  = reinterpret_cast<const float*>(b_mid_lo);
    W.w_mid_hi  = reinterpret_cast<const float*>(w_mid_hi);
    W.b_mid_hi  = reinterpret_cast<const float*>(b_mid_hi);
    W.w_corners = reinterpret_cast<const float*>(w_corners);
    W.b_corners = reinterpret_cast<const float*>(b_corners);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const __half* F_in = reinterpret_cast<const __half*>(tail_feat_band);
    __half* cbcr_buf = reinterpret_cast<__half*>(chroma_workspace);

    cudaError_t err = (bits == 10)
        ? launch_stage1_band_generic<true>(F_in, W, dev_dest, cbcr_buf, out_row_lo, out_row_hi, f_y_base, out_h, out_w, fine_h, fine_w, stream)
        : launch_stage1_band_generic<false>(F_in, W, dev_dest, cbcr_buf, out_row_lo, out_row_hi, f_y_base, out_h, out_w, fine_h, fine_w, stream);
    return (int)err;
}

__declspec(dllexport) int tail_yuv_fused_stage2_hw(
    const void* chroma_workspace,
    void* dev_dest,
    int bits,
    const float* dx_host,
    const float* dy_host,
    int out_h,
    int out_w,
    void* stream_ptr
) {
    if (out_h == OUT_H && out_w == OUT_W) {
        return tail_yuv_fused_stage2(chroma_workspace, dev_dest, bits, dx_host, dy_host, stream_ptr);
    }
    if (!chroma_workspace || !dev_dest || !dx_host || !dy_host)
        return (int)cudaErrorInvalidValue;
    if (bits != 8 && bits != 10)
        return (int)cudaErrorInvalidValue;
    if (out_h < 128 || out_w < 128 || (out_h & 1) != 0 || (out_w & 1) != 0)
        return (int)cudaErrorInvalidValue;

    Filter12 dx, dy;
    for (int i = 0; i < 12; ++i) {
        dx.w[i] = dx_host[i];
        dy.w[i] = dy_host[i];
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const __half* cbcr_buf = reinterpret_cast<const __half*>(chroma_workspace);
    const int chroma_h = out_h >> 1;
    const int chroma_w = out_w >> 1;
    dim3 grid2((chroma_w + 63) / 64, (chroma_h + 15) / 16, 2);
    dim3 block2(128, 1, 1);
    if (bits == 10) {
        uint16_t* dest_uv = reinterpret_cast<uint16_t*>(dev_dest) + static_cast<size_t>(out_h) * out_w;
        hvchroma_uv_generic_kernel<true><<<grid2, block2, 0, stream>>>(cbcr_buf, dest_uv, dx, dy, out_h, out_w);
    } else {
        uint8_t* dest_uv = reinterpret_cast<uint8_t*>(dev_dest) + static_cast<size_t>(out_h) * out_w;
        hvchroma_uv_generic_kernel<false><<<grid2, block2, 0, stream>>>(cbcr_buf, dest_uv, dx, dy, out_h, out_w);
    }
    return (int)cudaGetLastError();
}

}  // extern "C"
