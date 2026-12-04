// Phase C Track 3: Zero-TRT, Zero-Triton SM89 Prep & GMFlow CNNEncoder Engine.
//
// Contains:
//   1. Single-kernel Zero-Triton YUV420P (8/10-bit, Lanczos3/Bicubic) ->
//      1080p NativeEndpoints (phase16 HWC8 or planar RGB + 544x960 RGB + ImageNet-norm NHWC3),
//      eliminating 8.29 MB intermediate HBM round-trip and all Triton prep launches.
//   2. Zero-Triton CUDA normalize_rgb (NCHW -> ImageNet-normalized NHWC3 FP16).
//   3. Standalone Zero-TRT SM89 GMFlow CNNEncoder (encoder1, B=1 or B=2):
//      - Custom SM89 HMMA.16816.F32 conv1 (7x7 s=2 NHWC3 direct + fused IN Pass-1 stats)
//      - Custom SM89 HMMA.16816.F32 layer2.0/conv1 (3x3 s=2 + fused IN Pass-1 stats)
//      - Custom SM89 HMMA.16816.F32 1x1 convs (downsample.0 + bias + stats,
//        and encoder/conv2 + fused prologue IN+Add+ReLU + bias)
//      - Custom SM89 HMMA.16816.F32 3x3 s=1 convs with fused prologue IN+ReLU AND
//        fused epilogue shifted Chan-Welford IN Pass-1 stats (eliminates 100% of
//        standalone IN reduce passes and 8/13 standalone IN apply passes!).
//      - Ready for Winograd F(2x2, 3x3) upgrade on the 12 s=1 convs once
//        sm89_winograd_f2x2.cuh is locked.
//
// Strict invariants:
//   - 0B stack/local spill, 0 LDL, 0 STL, 0 HMMA16, 0 QMMA, 0 sm75_xmma, 0 hot-loop CALL
//   - 100% CUDA-graph capture compatible (caller-provided workspace & stream, zero atomics).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace gmfss_prep {

static constexpr size_t kAlignBytes = 256;

static inline size_t align_up(size_t v, size_t a = kAlignBytes) noexcept {
    return (v + a - 1) & ~(a - 1);
}

// ----------------------------------------------------------------------------
// Low-level SM80/SM89 PTX Primitives (strict FP16 -> FP32 HMMA.16816.F32)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_ca_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_ca_16_z(uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_z(uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Inline 24-bit accurate reciprocal for positive normal floats (ZERO CALL!).
__device__ __forceinline__ float fast_exact_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    y = fmaf(fmaf(-x, y, 1.0f), y, y);
    return y;
}

__device__ __forceinline__ void welford_combine(
    float& mean_a, float& m2_a, float& count_a,
    float mean_b, float m2_b, float count_b)
{
    if (count_b == 0.0f) return;
    if (count_a == 0.0f) {
        mean_a = mean_b;
        m2_a = m2_b;
        count_a = count_b;
        return;
    }
    float new_count = count_a + count_b;
    float inv_n = fast_exact_rcp(new_count);
    float delta = mean_b - mean_a;
    mean_a = fmaf(delta, count_b * inv_n, mean_a);
    m2_a = fmaf(delta * delta, count_a * count_b * inv_n, m2_a + m2_b);
    count_a = new_count;
}

__device__ __forceinline__ void unpack_u4_to_f8(uint4 raw, float out[8]) {
    __half2 h0, h1, h2, h3;
    memcpy(&h0, &raw.x, sizeof(uint32_t));
    memcpy(&h1, &raw.y, sizeof(uint32_t));
    memcpy(&h2, &raw.z, sizeof(uint32_t));
    memcpy(&h3, &raw.w, sizeof(uint32_t));
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    float2 f2 = __half22float2(h2);
    float2 f3 = __half22float2(h3);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ uint4 pack_f8_to_u4(const float in[8]) {
    __half2 h0 = __float22half2_rn(make_float2(in[0], in[1]));
    __half2 h1 = __float22half2_rn(make_float2(in[2], in[3]));
    __half2 h2 = __float22half2_rn(make_float2(in[4], in[5]));
    __half2 h3 = __float22half2_rn(make_float2(in[6], in[7]));
    uint4 raw;
    memcpy(&raw.x, &h0, sizeof(uint32_t));
    memcpy(&raw.y, &h1, sizeof(uint32_t));
    memcpy(&raw.z, &h2, sizeof(uint32_t));
    memcpy(&raw.w, &h3, sizeof(uint32_t));
    return raw;
}

// ============================================================================
// 1. Single-Kernel Zero-Triton 1080p YUV420P -> NativeEndpoints
//    Replaces Triton _up_x + _up_rgb_endpoints (eliminates 8.29 MB tmp HBM!).
// ============================================================================

struct YuvFilter6 {
    float ux0[6];
    float ux1[6];
    float uy0[6];
    float uy1[6];
};

__device__ __forceinline__ int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - 1 - i;
    }
    return i;
}

template <typename SrcT>
__device__ __forceinline__ void eval_rgb_row_from_smem(
    const SrcT* __restrict__ src_y,
    const float (*__restrict__ smem_cb)[64],
    const float (*__restrict__ smem_cr)[64],
    int sy,
    int x,
    int tx,
    int j_min,
    float inv_224s,
    float inv_219s,
    float off_128s,
    float off_16s,
    const YuvFilter6& filt,
    float& r, float& g, float& b)
{
    constexpr int W = 1920;
    const bool even = ((sy & 1) == 0);
    const int base_j = ((sy + 1) >> 1) - 3;
    float cb = 0.0f;
    float cr = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int jr = (base_j + k) - j_min;
        const float c = even ? filt.uy0[k] : filt.uy1[k];
        cb = __fadd_rn(cb, __fmul_rn(c, smem_cb[jr][tx]));
        cr = __fadd_rn(cr, __fmul_rn(c, smem_cr[jr][tx]));
    }
    cb = __fmul_rn(__fsub_rn(cb, off_128s), inv_224s);
    cr = __fmul_rn(__fsub_rn(cr, off_128s), inv_224s);
    const float y_raw = static_cast<float>(__ldg(src_y + sy * W + x));
    const float l = __fmul_rn(__fsub_rn(y_raw, off_16s), inv_219s);

    constexpr float kGCb = static_cast<float>(0.0722 * 1.8556 / 0.7152);
    constexpr float kGCr = static_cast<float>(0.2126 * 1.5748 / 0.7152);
    r = fminf(fmaxf(__fadd_rn(l, __fmul_rn(1.5748f, cr)), 0.0f), 1.0f);
    b = fminf(fmaxf(__fadd_rn(l, __fmul_rn(1.8556f, cb)), 0.0f), 1.0f);
    g = fminf(fmaxf(__fsub_rn(__fsub_rn(l, __fmul_rn(kGCb, cb)), __fmul_rn(kGCr, cr)), 0.0f), 1.0f);
}

template <typename SrcT, bool PHASE16>
__global__ void __launch_bounds__(256, 4)
yuv1080_to_endpoints_kernel(
    const SrcT* __restrict__ src,
    __half* __restrict__ full_out,
    __half* __restrict__ half_out,
    __half* __restrict__ norm_out,
    int32_t scale_int,
    YuvFilter6 filt)
{
    constexpr int H = 1080;
    constexpr int W = 1920;
    constexpr int CW = 960;
    constexpr int CH = 540;
    constexpr float kScaleY = 1080.0f / 1088.0f;

    // 5,120 B SMEM total; half_smem and norm_smem reuse the same buffer after vertical eval!
    __shared__ __align__(16) float smem_cb[10][64];
    __shared__ __align__(16) float smem_cr[10][64];

    const int tid = threadIdx.x;
    const int tx = tid & 63;    // 0..63 luma column in tile
    const int ty = tid >> 6;    // 0..3  py row in tile
    const int bx = blockIdx.x;  // 0..29 (30 tiles x 64 = 1920)
    const int by = blockIdx.y;  // 0..135 (136 tiles x 4 = 544)

    const int x = bx * 64 + tx;
    const int py = by * 4 + ty;

    // Compute exact chroma row window [j_min, j_max] needed by this 4-py (8-row) tile.
    const int r_first = by * 8;
    const int r_last = r_first + 7;
    const float y_first = fmaxf(__fmaf_rn(static_cast<float>(r_first) + 0.5f, kScaleY, -0.5f), 0.0f);
    const float y_last = fmaxf(__fmaf_rn(static_cast<float>(r_last) + 0.5f, kScaleY, -0.5f), 0.0f);
    const int sy_first = static_cast<int>(y_first);
    int sy_last = static_cast<int>(y_last) + 1;
    if (sy_last > 1079) sy_last = 1079;

    const int j_min = ((sy_first + 1) >> 1) - 3;
    const int j_max = ((sy_last + 1) >> 1) + 2;
    const int n_j = j_max - j_min + 1;  // always <= 10

    // Stage 1: Horizontal 6-tap chroma upsampling directly into SMEM (ZERO HBM tmp!).
    const SrcT* cb_plane = src + H * W;
    const SrcT* cr_plane = cb_plane + CH * CW;
    const int hx = x >> 1;
    const bool x_even = ((x & 1) == 0);

    int jj[6];
    float wx[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        jj[k] = reflect_idx(hx - 2 + k, CW);
        wx[k] = x_even ? filt.ux0[k] : filt.ux1[k];
    }

    for (int jr = ty; jr < n_j; jr += 4) {
        const int j_ref = reflect_idx(j_min + jr, CH);
        const SrcT* cb_row = cb_plane + j_ref * CW;
        const SrcT* cr_row = cr_plane + j_ref * CW;
        float v_cb = 0.0f;
        float v_cr = 0.0f;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const float scb = static_cast<float>(__ldg(cb_row + jj[k]));
            const float scr = static_cast<float>(__ldg(cr_row + jj[k]));
            v_cb = __fmaf_rn(scb, wx[k], v_cb);
            v_cr = __fmaf_rn(scr, wx[k], v_cr);
        }
        smem_cb[jr][tx] = v_cb;
        smem_cr[jr][tx] = v_cr;
    }
    __syncthreads();

    // Stage 2: Vertical 6-tap chroma + BT.709 YUV->RGB + 1080->1088 bilinear resize.
    const float s_f = static_cast<float>(scale_int);
    const float off_128s = 128.0f * s_f;
    const float off_16s = 16.0f * s_f;
    const float inv_224s = fast_exact_rcp(224.0f * s_f);
    const float inv_219s = fast_exact_rcp(219.0f * s_f);

    const int r0 = 2 * py;
    const int r1 = r0 + 1;
    const float y0 = fmaxf(__fmaf_rn(static_cast<float>(r0) + 0.5f, kScaleY, -0.5f), 0.0f);
    const int u0 = static_cast<int>(y0);
    const int l0 = (u0 + 1 < 1079) ? (u0 + 1) : 1079;
    const float f0 = __fsub_rn(y0, static_cast<float>(u0));

    const float y1 = fmaxf(__fmaf_rn(static_cast<float>(r1) + 0.5f, kScaleY, -0.5f), 0.0f);
    const int u1 = static_cast<int>(y1);
    const int l1 = (u1 + 1 < 1079) ? (u1 + 1) : 1079;
    const float f1 = __fsub_rn(y1, static_cast<float>(u1));

    float ru0, gu0, bu0;
    eval_rgb_row_from_smem(src, smem_cb, smem_cr, u0, x, tx, j_min,
                           inv_224s, inv_219s, off_128s, off_16s, filt, ru0, gu0, bu0);
    float rl0, gl0, bl0;
    if (l0 == u0) {
        rl0 = ru0; gl0 = gu0; bl0 = bu0;
    } else {
        eval_rgb_row_from_smem(src, smem_cb, smem_cr, l0, x, tx, j_min,
                               inv_224s, inv_219s, off_128s, off_16s, filt, rl0, gl0, bl0);
    }

    const float one_m_f0 = __fsub_rn(1.0f, f0);
    const float r_top = __fmaf_rn(one_m_f0, ru0, __fmul_rn(f0, rl0));
    const float g_top = __fmaf_rn(one_m_f0, gu0, __fmul_rn(f0, gl0));
    const float b_top = __fmaf_rn(one_m_f0, bu0, __fmul_rn(f0, bl0));

    float ru1, gu1, bu1;
    if (u1 == u0) {
        ru1 = ru0; gu1 = gu0; bu1 = bu0;
    } else {
        ru1 = rl0; gu1 = gl0; bu1 = bl0;
    }
    float rl1, gl1, bl1;
    if (l1 == l0) {
        rl1 = rl0; gl1 = gl0; bl1 = bl0;
    } else {
        eval_rgb_row_from_smem(src, smem_cb, smem_cr, l1, x, tx, j_min,
                               inv_224s, inv_219s, off_128s, off_16s, filt, rl1, gl1, bl1);
    }

    const float one_m_f1 = __fsub_rn(1.0f, f1);
    const float r_bot = __fmaf_rn(one_m_f1, ru1, __fmul_rn(f1, rl1));
    const float g_bot = __fmaf_rn(one_m_f1, gu1, __fmul_rn(f1, gl1));
    const float b_bot = __fmaf_rn(one_m_f1, bu1, __fmul_rn(f1, bl1));

    // Exchange (even, odd) x-pair within warp (100% coalesced full_out store & half/norm avg!).
    const float r_top_peer = __shfl_xor_sync(0xffffffffu, r_top, 1);
    const float g_top_peer = __shfl_xor_sync(0xffffffffu, g_top, 1);
    const float b_top_peer = __shfl_xor_sync(0xffffffffu, b_top, 1);
    const float r_bot_peer = __shfl_xor_sync(0xffffffffu, r_bot, 1);
    const float g_bot_peer = __shfl_xor_sync(0xffffffffu, g_bot, 1);
    const float b_bot_peer = __shfl_xor_sync(0xffffffffu, b_bot, 1);

    [[maybe_unused]] const int px = x >> 1;  // 0..959
    if constexpr (PHASE16) {
        // Even lane writes [ra, ga, ba, 0, rb, gb, bb, 0] (16 B).
        // Odd  lane writes [rc, gc, bc, 0, rd, gd, bd, 0] (16 B).
        // 32 lanes = 512 contiguous bytes -> 100% coalesced STG.E.128!
        float v0 = x_even ? r_top : r_bot_peer;
        float v1 = x_even ? g_top : g_bot_peer;
        float v2 = x_even ? b_top : b_bot_peer;
        float v4 = x_even ? r_top_peer : r_bot;
        float v5 = x_even ? g_top_peer : g_bot;
        float v6 = x_even ? b_top_peer : b_bot;
        __half2 p0 = __float22half2_rn(make_float2(v0, v1));
        __half2 p1 = __float22half2_rn(make_float2(v2, 0.0f));
        __half2 p2 = __float22half2_rn(make_float2(v4, v5));
        __half2 p3 = __float22half2_rn(make_float2(v6, 0.0f));
        uint4 out_u4;
        memcpy(&out_u4.x, &p0, 4);
        memcpy(&out_u4.y, &p1, 4);
        memcpy(&out_u4.z, &p2, 4);
        memcpy(&out_u4.w, &p3, 4);
        uint4* full_u4 = reinterpret_cast<uint4*>(full_out);
        full_u4[(static_cast<size_t>(py) * 960 + px) * 2 + (x & 1)] = out_u4;
    } else {
        constexpr size_t kPlane = 1088 * W;
        full_out[r0 * W + x] = __float2half_rn(r_top);
        full_out[r1 * W + x] = __float2half_rn(r_bot);
        full_out[kPlane + r0 * W + x] = __float2half_rn(g_top);
        full_out[kPlane + r1 * W + x] = __float2half_rn(g_bot);
        full_out[2 * kPlane + r0 * W + x] = __float2half_rn(b_top);
        full_out[2 * kPlane + r1 * W + x] = __float2half_rn(b_bot);
    }

    // Reuse smem_cb (2,560 B) to stage half_out (768 B) + norm_out (768 B) for coalesced STG.E.128!
    __syncthreads();
    __half* s_half = reinterpret_cast<__half*>(smem_cb);       // [4][3][32] = 384 halfs (768 B)
    __half* s_norm = s_half + 4 * 3 * 32;                      // [4][96]    = 384 halfs (768 B)

    if (x_even) {
        const int pxl = tx >> 1;  // 0..31
        const float ra = r_top, rb = r_top_peer, rc = r_bot, rd = r_bot_peer;
        const float ga = g_top, gb = g_top_peer, gc = g_bot, gd = g_bot_peer;
        const float ba = b_top, bb = b_top_peer, bc = b_bot, bd = b_bot_peer;

        const __half rm = __float2half_rn(__fmaf_rn(
            0.5f, __fmaf_rn(0.5f, ra, __fmul_rn(0.5f, rb)),
            __fmul_rn(0.5f, __fmaf_rn(0.5f, rc, __fmul_rn(0.5f, rd)))));
        const __half gm = __float2half_rn(__fmaf_rn(
            0.5f, __fmaf_rn(0.5f, ga, __fmul_rn(0.5f, gb)),
            __fmul_rn(0.5f, __fmaf_rn(0.5f, gc, __fmul_rn(0.5f, gd)))));
        const __half bm = __float2half_rn(__fmaf_rn(
            0.5f, __fmaf_rn(0.5f, ba, __fmul_rn(0.5f, bb)),
            __fmul_rn(0.5f, __fmaf_rn(0.5f, bc, __fmul_rn(0.5f, bd)))));

        s_half[(ty * 3 + 0) * 32 + pxl] = rm;
        s_half[(ty * 3 + 1) * 32 + pxl] = gm;
        s_half[(ty * 3 + 2) * 32 + pxl] = bm;

        // Exact IEEE round-to-nearest reciprocal multiply / div for ImageNet norm (ZERO CALL).
        constexpr float kInvR = 1.0f / 0.229f;
        constexpr float kInvG = 1.0f / 0.224f;
        constexpr float kInvB = 1.0f / 0.225f;
        // Use 1-step refined exact quotient for bit-parity with div.rn.f32:
        auto div_const_rn = [](float num, float den, float inv_den) -> float {
            float q = __fmul_rn(num, inv_den);
            float rem = __fmaf_rn(-q, den, num);
            return __fmaf_rn(rem, inv_den, q);
        };
        const __half rn = __float2half_rn(div_const_rn(__fsub_rn(__half2float(rm), 0.485f), 0.229f, kInvR));
        const __half gn = __float2half_rn(div_const_rn(__fsub_rn(__half2float(gm), 0.456f), 0.224f, kInvG));
        const __half bn = __float2half_rn(div_const_rn(__fsub_rn(__half2float(bm), 0.406f), 0.225f, kInvB));

        s_norm[ty * 96 + pxl * 3 + 0] = rn;
        s_norm[ty * 96 + pxl * 3 + 1] = gn;
        s_norm[ty * 96 + pxl * 3 + 2] = bn;
    }
    __syncthreads();

    // Coalesced 16B stores for half_out (48 uint4s) and norm_out (48 uint4s).
    const int px_base = bx * 32;
    if (tid < 48) {
        const int r_loc = tid / 12;          // 0..3
        const int rem = tid - r_loc * 12;    // 0..11
        const int plane = rem >> 2;          // 0..2
        const int vec = rem & 3;             // 0..3 (8 halfs each)
        const int out_py = by * 4 + r_loc;
        const uint4 val = *reinterpret_cast<const uint4*>(s_half + (r_loc * 3 + plane) * 32 + vec * 8);
        *reinterpret_cast<uint4*>(half_out + (static_cast<size_t>(plane) * 544 + out_py) * 960 + px_base + vec * 8) = val;
    } else if (tid < 96) {
        const int idx = tid - 48;            // 0..47
        const int r_loc = idx / 12;          // 0..3
        const int vec = idx - r_loc * 12;    // 0..11 (8 halfs each -> 96 halfs/row)
        const int out_py = by * 4 + r_loc;
        const uint4 val = *reinterpret_cast<const uint4*>(s_norm + r_loc * 96 + vec * 8);
        *reinterpret_cast<uint4*>(norm_out + (static_cast<size_t>(out_py) * 960 + px_base) * 3 + vec * 8) = val;
    }
}

// ============================================================================
// 1b. Dynamic Any-Resolution Zero-Triton YUV420P -> NativeEndpoints
//     - 1D-Y fast path when W_in == W_pad (zero X-lerp; skips Y-lerp when H_in == H_pad)
//     - General 2D align_corners=False bilinear path when W_in < W_pad
//     - Scalar __ldg reads from src_yuv (safe for odd CW e.g. 854x480 CW=427)
//     - 100% 16B-aligned STG.E.128 writes to full_out/half_out/norm_out (W_pad % 64 == 0)
// ============================================================================

template <typename SrcT, int SMEM_COLS>
__device__ __forceinline__ void eval_rgb_row_from_smem_dyn(
    const SrcT* __restrict__ src_y,
    const float (*__restrict__ smem_cb)[SMEM_COLS],
    const float (*__restrict__ smem_cr)[SMEM_COLS],
    int sy,
    int x,
    int W_in,
    int s_col,
    int j_min,
    float inv_224s,
    float inv_219s,
    float off_128s,
    float off_16s,
    const YuvFilter6& filt,
    float& r, float& g, float& b)
{
    const bool even = ((sy & 1) == 0);
    const int base_j = ((sy + 1) >> 1) - 3;
    float cb = 0.0f;
    float cr = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int jr = (base_j + k) - j_min;
        const float c = even ? filt.uy0[k] : filt.uy1[k];
        cb = __fadd_rn(cb, __fmul_rn(c, smem_cb[jr][s_col]));
        cr = __fadd_rn(cr, __fmul_rn(c, smem_cr[jr][s_col]));
    }
    cb = __fmul_rn(__fsub_rn(cb, off_128s), inv_224s);
    cr = __fmul_rn(__fsub_rn(cr, off_128s), inv_224s);
    const float y_raw = static_cast<float>(__ldg(src_y + static_cast<size_t>(sy) * W_in + x));
    const float l = __fmul_rn(__fsub_rn(y_raw, off_16s), inv_219s);

    constexpr float kGCb = static_cast<float>(0.0722 * 1.8556 / 0.7152);
    constexpr float kGCr = static_cast<float>(0.2126 * 1.5748 / 0.7152);
    r = fminf(fmaxf(__fadd_rn(l, __fmul_rn(1.5748f, cr)), 0.0f), 1.0f);
    b = fminf(fmaxf(__fadd_rn(l, __fmul_rn(1.8556f, cb)), 0.0f), 1.0f);
    g = fminf(fmaxf(__fsub_rn(__fsub_rn(l, __fmul_rn(kGCb, cb)), __fmul_rn(kGCr, cr)), 0.0f), 1.0f);
}

template <bool PHASE16>
__device__ __forceinline__ void store_endpoints_tile_dyn(
    __half* __restrict__ full_out,
    __half* __restrict__ half_out,
    __half* __restrict__ norm_out,
    __half* __restrict__ s_stage,
    float r_top, float g_top, float b_top,
    float r_bot, float g_bot, float b_bot,
    int H_pad, int W_pad,
    int bx, int by, int tx, int ty, int tid)
{
    const int L1_H = H_pad >> 1;
    const int L1_W = W_pad >> 1;
    const int x = bx * 64 + tx;
    const int py = by * 4 + ty;
    const int r0 = 2 * py;
    const int r1 = r0 + 1;
    const bool x_even = ((x & 1) == 0);

    const float r_top_peer = __shfl_xor_sync(0xffffffffu, r_top, 1);
    const float g_top_peer = __shfl_xor_sync(0xffffffffu, g_top, 1);
    const float b_top_peer = __shfl_xor_sync(0xffffffffu, b_top, 1);
    const float r_bot_peer = __shfl_xor_sync(0xffffffffu, r_bot, 1);
    const float g_bot_peer = __shfl_xor_sync(0xffffffffu, g_bot, 1);
    const float b_bot_peer = __shfl_xor_sync(0xffffffffu, b_bot, 1);

    [[maybe_unused]] const int px = x >> 1;
    if constexpr (PHASE16) {
        const float v0 = x_even ? r_top : r_bot_peer;
        const float v1 = x_even ? g_top : g_bot_peer;
        const float v2 = x_even ? b_top : b_bot_peer;
        const float v4 = x_even ? r_top_peer : r_bot;
        const float v5 = x_even ? g_top_peer : g_bot;
        const float v6 = x_even ? b_top_peer : b_bot;
        const __half2 p0 = __float22half2_rn(make_float2(v0, v1));
        const __half2 p1 = __float22half2_rn(make_float2(v2, 0.0f));
        const __half2 p2 = __float22half2_rn(make_float2(v4, v5));
        const __half2 p3 = __float22half2_rn(make_float2(v6, 0.0f));
        uint4 out_u4;
        memcpy(&out_u4.x, &p0, 4);
        memcpy(&out_u4.y, &p1, 4);
        memcpy(&out_u4.z, &p2, 4);
        memcpy(&out_u4.w, &p3, 4);
        uint4* full_u4 = reinterpret_cast<uint4*>(full_out);
        full_u4[(static_cast<size_t>(py) * L1_W + px) * 2 + (x & 1)] = out_u4;
    } else {
        const size_t kPlane = static_cast<size_t>(H_pad) * W_pad;
        full_out[static_cast<size_t>(r0) * W_pad + x] = __float2half_rn(r_top);
        full_out[static_cast<size_t>(r1) * W_pad + x] = __float2half_rn(r_bot);
        full_out[kPlane + static_cast<size_t>(r0) * W_pad + x] = __float2half_rn(g_top);
        full_out[kPlane + static_cast<size_t>(r1) * W_pad + x] = __float2half_rn(g_bot);
        full_out[2 * kPlane + static_cast<size_t>(r0) * W_pad + x] = __float2half_rn(b_top);
        full_out[2 * kPlane + static_cast<size_t>(r1) * W_pad + x] = __float2half_rn(b_bot);
    }

    __syncthreads();
    __half* s_half = s_stage;
    __half* s_norm = s_half + 4 * 3 * 32;

    if (x_even) {
        const int pxl = tx >> 1;
        const float ra = r_top, rb = r_top_peer, rc = r_bot, rd = r_bot_peer;
        const float ga = g_top, gb = g_top_peer, gc = g_bot, gd = g_bot_peer;
        const float ba = b_top, bb = b_top_peer, bc = b_bot, bd = b_bot_peer;

        const __half rm = __float2half_rn(__fmaf_rn(
            0.5f, __fmaf_rn(0.5f, ra, __fmul_rn(0.5f, rb)),
            __fmul_rn(0.5f, __fmaf_rn(0.5f, rc, __fmul_rn(0.5f, rd)))));
        const __half gm = __float2half_rn(__fmaf_rn(
            0.5f, __fmaf_rn(0.5f, ga, __fmul_rn(0.5f, gb)),
            __fmul_rn(0.5f, __fmaf_rn(0.5f, gc, __fmul_rn(0.5f, gd)))));
        const __half bm = __float2half_rn(__fmaf_rn(
            0.5f, __fmaf_rn(0.5f, ba, __fmul_rn(0.5f, bb)),
            __fmul_rn(0.5f, __fmaf_rn(0.5f, bc, __fmul_rn(0.5f, bd)))));

        s_half[(ty * 3 + 0) * 32 + pxl] = rm;
        s_half[(ty * 3 + 1) * 32 + pxl] = gm;
        s_half[(ty * 3 + 2) * 32 + pxl] = bm;

        constexpr float kInvR = 1.0f / 0.229f;
        constexpr float kInvG = 1.0f / 0.224f;
        constexpr float kInvB = 1.0f / 0.225f;
        auto div_const_rn = [](float num, float den, float inv_den) -> float {
            float q = __fmul_rn(num, inv_den);
            float rem = __fmaf_rn(-q, den, num);
            return __fmaf_rn(rem, inv_den, q);
        };
        const __half rn = __float2half_rn(div_const_rn(__fsub_rn(__half2float(rm), 0.485f), 0.229f, kInvR));
        const __half gn = __float2half_rn(div_const_rn(__fsub_rn(__half2float(gm), 0.456f), 0.224f, kInvG));
        const __half bn = __float2half_rn(div_const_rn(__fsub_rn(__half2float(bm), 0.406f), 0.225f, kInvB));

        s_norm[ty * 96 + pxl * 3 + 0] = rn;
        s_norm[ty * 96 + pxl * 3 + 1] = gn;
        s_norm[ty * 96 + pxl * 3 + 2] = bn;
    }
    __syncthreads();

    const int px_base = bx * 32;
    if (tid < 48) {
        const int r_loc = tid / 12;
        const int rem = tid - r_loc * 12;
        const int plane = rem >> 2;
        const int vec = rem & 3;
        const int out_py = by * 4 + r_loc;
        const uint4 val = *reinterpret_cast<const uint4*>(s_half + (r_loc * 3 + plane) * 32 + vec * 8);
        *reinterpret_cast<uint4*>(half_out + (static_cast<size_t>(plane) * L1_H + out_py) * L1_W + px_base + vec * 8) = val;
    } else if (tid < 96) {
        const int idx = tid - 48;
        const int r_loc = idx / 12;
        const int vec = idx - r_loc * 12;
        const int out_py = by * 4 + r_loc;
        const uint4 val = *reinterpret_cast<const uint4*>(s_norm + r_loc * 96 + vec * 8);
        *reinterpret_cast<uint4*>(norm_out + (static_cast<size_t>(out_py) * L1_W + px_base) * 3 + vec * 8) = val;
    }
}

template <typename SrcT, bool PHASE16, bool SAME_H>
__global__ void __launch_bounds__(256, 4)
yuv1dy_to_endpoints_kernel(
    const SrcT* __restrict__ src,
    __half* __restrict__ full_out,
    __half* __restrict__ half_out,
    __half* __restrict__ norm_out,
    int32_t H_in, int32_t W_in,
    int32_t H_pad,
    float scale_y,
    int32_t scale_int,
    YuvFilter6 filt)
{
    const int CW = W_in >> 1;
    const int CH = H_in >> 1;

    __shared__ __align__(16) float smem_cb[12][64];
    __shared__ __align__(16) float smem_cr[12][64];

    const int tid = threadIdx.x;
    const int tx = tid & 63;
    const int ty = tid >> 6;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int x = bx * 64 + tx;
    const int py = by * 4 + ty;

    const int r_first = by * 8;
    const int r_last = r_first + 7;
    int sy_first, sy_last;
    if constexpr (SAME_H) {
        sy_first = r_first;
        sy_last = r_last;
    } else {
        const float y_first = fmaxf(__fmaf_rn(static_cast<float>(r_first) + 0.5f, scale_y, -0.5f), 0.0f);
        const float y_last = fmaxf(__fmaf_rn(static_cast<float>(r_last) + 0.5f, scale_y, -0.5f), 0.0f);
        sy_first = static_cast<int>(y_first);
        if (sy_first > H_in - 1) sy_first = H_in - 1;
        sy_last = static_cast<int>(y_last) + 1;
        if (sy_last > H_in - 1) sy_last = H_in - 1;
    }

    const int j_min = ((sy_first + 1) >> 1) - 3;
    const int j_max = ((sy_last + 1) >> 1) + 2;
    const int n_j = j_max - j_min + 1;

    const SrcT* cb_plane = src + static_cast<size_t>(H_in) * W_in;
    const SrcT* cr_plane = cb_plane + static_cast<size_t>(CH) * CW;
    const int hx = x >> 1;
    const bool x_even = ((x & 1) == 0);

    int jj[6];
    float wx[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        jj[k] = reflect_idx(hx - 2 + k, CW);
        wx[k] = x_even ? filt.ux0[k] : filt.ux1[k];
    }

    for (int jr = ty; jr < n_j; jr += 4) {
        const int j_ref = reflect_idx(j_min + jr, CH);
        const SrcT* cb_row = cb_plane + static_cast<size_t>(j_ref) * CW;
        const SrcT* cr_row = cr_plane + static_cast<size_t>(j_ref) * CW;
        float v_cb = 0.0f;
        float v_cr = 0.0f;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const float scb = static_cast<float>(__ldg(cb_row + jj[k]));
            const float scr = static_cast<float>(__ldg(cr_row + jj[k]));
            v_cb = __fmaf_rn(scb, wx[k], v_cb);
            v_cr = __fmaf_rn(scr, wx[k], v_cr);
        }
        smem_cb[jr][tx] = v_cb;
        smem_cr[jr][tx] = v_cr;
    }
    __syncthreads();

    const float s_f = static_cast<float>(scale_int);
    const float off_128s = 128.0f * s_f;
    const float off_16s = 16.0f * s_f;
    const float inv_224s = fast_exact_rcp(224.0f * s_f);
    const float inv_219s = fast_exact_rcp(219.0f * s_f);

    const int r0 = 2 * py;
    const int r1 = r0 + 1;
    float r_top, g_top, b_top, r_bot, g_bot, b_bot;

    if constexpr (SAME_H) {
        eval_rgb_row_from_smem_dyn<SrcT, 64>(
            src, smem_cb, smem_cr, r0, x, W_in, tx, j_min,
            inv_224s, inv_219s, off_128s, off_16s, filt, r_top, g_top, b_top);
        eval_rgb_row_from_smem_dyn<SrcT, 64>(
            src, smem_cb, smem_cr, r1, x, W_in, tx, j_min,
            inv_224s, inv_219s, off_128s, off_16s, filt, r_bot, g_bot, b_bot);
    } else {
        const float y0 = fmaxf(__fmaf_rn(static_cast<float>(r0) + 0.5f, scale_y, -0.5f), 0.0f);
        int u0 = static_cast<int>(y0);
        if (u0 > H_in - 1) u0 = H_in - 1;
        const int l0 = (u0 + 1 < H_in - 1) ? (u0 + 1) : (H_in - 1);
        const float f0 = __fsub_rn(y0, static_cast<float>(u0));

        const float y1 = fmaxf(__fmaf_rn(static_cast<float>(r1) + 0.5f, scale_y, -0.5f), 0.0f);
        int u1 = static_cast<int>(y1);
        if (u1 > H_in - 1) u1 = H_in - 1;
        const int l1 = (u1 + 1 < H_in - 1) ? (u1 + 1) : (H_in - 1);
        const float f1 = __fsub_rn(y1, static_cast<float>(u1));

        float ru0, gu0, bu0;
        eval_rgb_row_from_smem_dyn<SrcT, 64>(
            src, smem_cb, smem_cr, u0, x, W_in, tx, j_min,
            inv_224s, inv_219s, off_128s, off_16s, filt, ru0, gu0, bu0);
        float rl0, gl0, bl0;
        if (l0 == u0) {
            rl0 = ru0; gl0 = gu0; bl0 = bu0;
        } else {
            eval_rgb_row_from_smem_dyn<SrcT, 64>(
                src, smem_cb, smem_cr, l0, x, W_in, tx, j_min,
                inv_224s, inv_219s, off_128s, off_16s, filt, rl0, gl0, bl0);
        }

        const float one_m_f0 = __fsub_rn(1.0f, f0);
        r_top = __fmaf_rn(one_m_f0, ru0, __fmul_rn(f0, rl0));
        g_top = __fmaf_rn(one_m_f0, gu0, __fmul_rn(f0, gl0));
        b_top = __fmaf_rn(one_m_f0, bu0, __fmul_rn(f0, bl0));

        float ru1, gu1, bu1;
        if (u1 == u0) {
            ru1 = ru0; gu1 = gu0; bu1 = bu0;
        } else if (u1 == l0) {
            ru1 = rl0; gu1 = gl0; bu1 = bl0;
        } else {
            eval_rgb_row_from_smem_dyn<SrcT, 64>(
                src, smem_cb, smem_cr, u1, x, W_in, tx, j_min,
                inv_224s, inv_219s, off_128s, off_16s, filt, ru1, gu1, bu1);
        }

        float rl1, gl1, bl1;
        if (l1 == l0) {
            rl1 = rl0; gl1 = gl0; bl1 = bl0;
        } else if (l1 == u1) {
            rl1 = ru1; gl1 = gu1; bl1 = bu1;
        } else {
            eval_rgb_row_from_smem_dyn<SrcT, 64>(
                src, smem_cb, smem_cr, l1, x, W_in, tx, j_min,
                inv_224s, inv_219s, off_128s, off_16s, filt, rl1, gl1, bl1);
        }

        const float one_m_f1 = __fsub_rn(1.0f, f1);
        r_bot = __fmaf_rn(one_m_f1, ru1, __fmul_rn(f1, rl1));
        g_bot = __fmaf_rn(one_m_f1, gu1, __fmul_rn(f1, gl1));
        b_bot = __fmaf_rn(one_m_f1, bu1, __fmul_rn(f1, bl1));
    }

    store_endpoints_tile_dyn<PHASE16>(
        full_out, half_out, norm_out, reinterpret_cast<__half*>(smem_cb),
        r_top, g_top, b_top, r_bot, g_bot, b_bot,
        H_pad, W_in, bx, by, tx, ty, tid);
}

template <typename SrcT, bool PHASE16>
__global__ void __launch_bounds__(256, 4)
yuv2d_to_endpoints_kernel(
    const SrcT* __restrict__ src,
    __half* __restrict__ full_out,
    __half* __restrict__ half_out,
    __half* __restrict__ norm_out,
    int32_t H_in, int32_t W_in,
    int32_t H_pad, int32_t W_pad,
    float scale_y, float scale_x,
    int32_t scale_int,
    YuvFilter6 filt)
{
    const int CW = W_in >> 1;
    const int CH = H_in >> 1;

    // 54 * 68 * 4 = 14,688 B SMEM -> 4 CTAs/SM = 58.8 KB <= 99 KB!
    __shared__ __align__(16) float smem_cb[12][68];
    __shared__ __align__(16) float smem_cr[12][68];
    __shared__ __align__(16) float smem_r[10][68];
    __shared__ __align__(16) float smem_g[10][68];
    __shared__ __align__(16) float smem_b[10][68];

    const int tid = threadIdx.x;
    const int tx = tid & 63;
    const int ty = tid >> 6;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int r_first = by * 8;
    const int r_last = r_first + 7;
    const float y_first = fmaxf(__fmaf_rn(static_cast<float>(r_first) + 0.5f, scale_y, -0.5f), 0.0f);
    const float y_last = fmaxf(__fmaf_rn(static_cast<float>(r_last) + 0.5f, scale_y, -0.5f), 0.0f);
    int sy_first = static_cast<int>(y_first);
    if (sy_first > H_in - 1) sy_first = H_in - 1;
    int sy_last = static_cast<int>(y_last) + 1;
    if (sy_last > H_in - 1) sy_last = H_in - 1;
    const int n_sy = sy_last - sy_first + 1;

    const int j_min = ((sy_first + 1) >> 1) - 3;
    const int j_max = ((sy_last + 1) >> 1) + 2;
    const int n_j = j_max - j_min + 1;

    const int x_first = bx * 64;
    const int x_last = x_first + 63;
    const float xf_first = fmaxf(__fmaf_rn(static_cast<float>(x_first) + 0.5f, scale_x, -0.5f), 0.0f);
    const float xf_last = fmaxf(__fmaf_rn(static_cast<float>(x_last) + 0.5f, scale_x, -0.5f), 0.0f);
    int sx_first = static_cast<int>(xf_first);
    if (sx_first > W_in - 1) sx_first = W_in - 1;
    int sx_last = static_cast<int>(xf_last) + 1;
    if (sx_last > W_in - 1) sx_last = W_in - 1;
    const int n_sx = sx_last - sx_first + 1;

    // Stage 1: Horizontal 6-tap chroma upsampling directly into SMEM (scalar __ldg, odd-CW safe).
    const SrcT* cb_plane = src + static_cast<size_t>(H_in) * W_in;
    const SrcT* cr_plane = cb_plane + static_cast<size_t>(CH) * CW;

    auto fill_chroma_col = [&](int s_col) {
        const int sx = sx_first + s_col;
        const int hx = sx >> 1;
        const bool sx_even = ((sx & 1) == 0);
        int jj[6];
        float wx[6];
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            jj[k] = reflect_idx(hx - 2 + k, CW);
            wx[k] = sx_even ? filt.ux0[k] : filt.ux1[k];
        }
        for (int jr = ty; jr < n_j; jr += 4) {
            const int j_ref = reflect_idx(j_min + jr, CH);
            const SrcT* cb_row = cb_plane + static_cast<size_t>(j_ref) * CW;
            const SrcT* cr_row = cr_plane + static_cast<size_t>(j_ref) * CW;
            float v_cb = 0.0f;
            float v_cr = 0.0f;
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                const float scb = static_cast<float>(__ldg(cb_row + jj[k]));
                const float scr = static_cast<float>(__ldg(cr_row + jj[k]));
                v_cb = __fmaf_rn(scb, wx[k], v_cb);
                v_cr = __fmaf_rn(scr, wx[k], v_cr);
            }
            smem_cb[jr][s_col] = v_cb;
            smem_cr[jr][s_col] = v_cr;
        }
    };

    if (tx < n_sx) fill_chroma_col(tx);
    if (tx + 64 < n_sx) fill_chroma_col(tx + 64);
    __syncthreads();

    // Stage 2: Vertical 6-tap chroma + BT.709 YUV->RGB for source bounding box into SMEM.
    const float s_f = static_cast<float>(scale_int);
    const float off_128s = 128.0f * s_f;
    const float off_16s = 16.0f * s_f;
    const float inv_224s = fast_exact_rcp(224.0f * s_f);
    const float inv_219s = fast_exact_rcp(219.0f * s_f);

    auto fill_rgb_col = [&](int s_col) {
        const int sx = sx_first + s_col;
        for (int sr = ty; sr < n_sy; sr += 4) {
            const int sy = sy_first + sr;
            float rr, gg, bb;
            eval_rgb_row_from_smem_dyn<SrcT, 68>(
                src, smem_cb, smem_cr, sy, sx, W_in, s_col, j_min,
                inv_224s, inv_219s, off_128s, off_16s, filt, rr, gg, bb);
            smem_r[sr][s_col] = rr;
            smem_g[sr][s_col] = gg;
            smem_b[sr][s_col] = bb;
        }
    };

    if (tx < n_sx) fill_rgb_col(tx);
    if (tx + 64 < n_sx) fill_rgb_col(tx + 64);
    __syncthreads();

    // Stage 3: Exact 2D align_corners=False bilinear interpolation from SMEM RGB box.
    const int x_out = bx * 64 + tx;
    const float xf = fmaxf(__fmaf_rn(static_cast<float>(x_out) + 0.5f, scale_x, -0.5f), 0.0f);
    int ux = static_cast<int>(xf);
    if (ux > W_in - 1) ux = W_in - 1;
    const int lx = (ux + 1 < W_in - 1) ? (ux + 1) : (W_in - 1);
    const float fx = __fsub_rn(xf, static_cast<float>(ux));
    const float one_m_fx = __fsub_rn(1.0f, fx);
    const int ux_loc = ux - sx_first;
    const int lx_loc = lx - sx_first;

    const int py = by * 4 + ty;
    const int r0 = 2 * py;
    const int r1 = r0 + 1;

    auto sample_2d_row = [&](int r, float& r_out, float& g_out, float& b_out) {
        const float yf = fmaxf(__fmaf_rn(static_cast<float>(r) + 0.5f, scale_y, -0.5f), 0.0f);
        int uy = static_cast<int>(yf);
        if (uy > H_in - 1) uy = H_in - 1;
        const int ly = (uy + 1 < H_in - 1) ? (uy + 1) : (H_in - 1);
        const float fy = __fsub_rn(yf, static_cast<float>(uy));
        const float one_m_fy = __fsub_rn(1.0f, fy);
        const int uy_loc = uy - sy_first;
        const int ly_loc = ly - sy_first;

        const float r_u = __fmaf_rn(one_m_fx, smem_r[uy_loc][ux_loc], __fmul_rn(fx, smem_r[uy_loc][lx_loc]));
        const float r_l = __fmaf_rn(one_m_fx, smem_r[ly_loc][ux_loc], __fmul_rn(fx, smem_r[ly_loc][lx_loc]));
        r_out = __fmaf_rn(one_m_fy, r_u, __fmul_rn(fy, r_l));

        const float g_u = __fmaf_rn(one_m_fx, smem_g[uy_loc][ux_loc], __fmul_rn(fx, smem_g[uy_loc][lx_loc]));
        const float g_l = __fmaf_rn(one_m_fx, smem_g[ly_loc][ux_loc], __fmul_rn(fx, smem_g[ly_loc][lx_loc]));
        g_out = __fmaf_rn(one_m_fy, g_u, __fmul_rn(fy, g_l));

        const float b_u = __fmaf_rn(one_m_fx, smem_b[uy_loc][ux_loc], __fmul_rn(fx, smem_b[uy_loc][lx_loc]));
        const float b_l = __fmaf_rn(one_m_fx, smem_b[ly_loc][ux_loc], __fmul_rn(fx, smem_b[ly_loc][lx_loc]));
        b_out = __fmaf_rn(one_m_fy, b_u, __fmul_rn(fy, b_l));
    };

    float r_top, g_top, b_top, r_bot, g_bot, b_bot;
    sample_2d_row(r0, r_top, g_top, b_top);
    sample_2d_row(r1, r_bot, g_bot, b_bot);

    store_endpoints_tile_dyn<PHASE16>(
        full_out, half_out, norm_out, reinterpret_cast<__half*>(smem_cb),
        r_top, g_top, b_top, r_bot, g_bot, b_bot,
        H_pad, W_pad, bx, by, tx, ty, tid);
}

// ============================================================================
// 2. Zero-Triton CUDA normalize_rgb (NCHW FP16 -> NHWC3 FP16 ImageNet-norm)
// ============================================================================

__global__ void __launch_bounds__(256, 4)
normalize_rgb_nchw_to_nhwc_kernel(
    const __half* __restrict__ rgb,
    __half* __restrict__ out_nhwc,
    int32_t H, int32_t W,
    int64_t sb, int64_t sc, int64_t sh, int64_t sw)
{
    const int hw = H * W;
    const int pix = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (pix >= hw) return;

    const int h = pix / W;
    const int w = pix - h * W;
    const int64_t base = b * sb + h * sh + w * sw;

    auto div_const_rn = [](float num, float den, float inv_den) -> float {
        float q = __fmul_rn(num, inv_den);
        float rem = __fmaf_rn(-q, den, num);
        return __fmaf_rn(rem, inv_den, q);
    };

    const float r = __half2float(__ldg(rgb + base + 0 * sc));
    const float g = __half2float(__ldg(rgb + base + 1 * sc));
    const float bl = __half2float(__ldg(rgb + base + 2 * sc));

    const size_t dst = (static_cast<size_t>(b) * hw + pix) * 3;
    out_nhwc[dst + 0] = __float2half_rn(div_const_rn(__fsub_rn(r, 0.485f), 0.229f, 1.0f / 0.229f));
    out_nhwc[dst + 1] = __float2half_rn(div_const_rn(__fsub_rn(g, 0.456f), 0.224f, 1.0f / 0.224f));
    out_nhwc[dst + 2] = __float2half_rn(div_const_rn(__fsub_rn(bl, 0.406f), 0.225f, 1.0f / 0.225f));
}

// ============================================================================
// 3. InstanceNorm2d Finalize & Residual-Boundary Apply Kernels
// ============================================================================

template <int C>
__global__ void __launch_bounds__(512, 2)
finalize_stats_tree_kernel(
    const float2* __restrict__ ws_stats,
    const float* __restrict__ ws_cnt,
    float2* __restrict__ ws_final,
    int32_t num_reduce_blocks,
    int32_t slot_stats_stride,
    int32_t slot_cnt_stride,
    float eps)
{
    // Grid: (C / 4, num_streams, N) -> 16/24/32 CTAs, 4 float2s = 32B exact L2 sector!
    // Block: 512 threads = 16 warps = 4 channels x 128 parallel lanes/channel.
    const int tid = threadIdx.x;
    const int ch_local = tid & 3;      // 0..3
    const int r = tid >> 2;            // 0..127
    const int warp = tid >> 5;         // 0..15
    const int lane = tid & 31;         // 0..31
    const int c = blockIdx.x * 4 + ch_local;
    const int s = blockIdx.y;
    const int n = blockIdx.z;
    const int slot = n * gridDim.y + s;

    const float2* st_ptr = ws_stats + static_cast<size_t>(slot) * slot_stats_stride;
    const float* cnt_ptr = ws_cnt + static_cast<size_t>(slot) * slot_cnt_stride;

    float fm = 0.0f, fm2 = 0.0f, fc = 0.0f;
    for (int b = r; b < num_reduce_blocks; b += 128) {
        float2 st = __ldg(st_ptr + static_cast<size_t>(b) * C + c);
        float bc = __ldg(cnt_ptr + b);
        welford_combine(fm, fm2, fc, st.x, st.y, bc);
    }

    // Intra-warp tree reduce across 8 lanes sharing ch_local: {ch, ch+4, ..., ch+28}.
    #pragma unroll
    for (int delta = 16; delta >= 4; delta >>= 1) {
        float mo = __shfl_down_sync(0xffffffffu, fm, delta);
        float m2o = __shfl_down_sync(0xffffffffu, fm2, delta);
        float co = __shfl_down_sync(0xffffffffu, fc, delta);
        welford_combine(fm, fm2, fc, mo, m2o, co);
    }

    __shared__ float2 s_wstats[16][4];
    __shared__ float s_wcnt[16];
    if (lane < 4) {
        s_wstats[warp][ch_local] = make_float2(fm, fm2);
        if (lane == 0) s_wcnt[warp] = fc;
    }
    __syncthreads();

    if (tid < 4) {
        float gm = 0.0f, gm2 = 0.0f, gc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            float2 st = s_wstats[w][tid];
            welford_combine(gm, gm2, gc, st.x, st.y, s_wcnt[w]);
        }
        float var = (gc > 0.0f) ? fmaxf(gm2 * fast_exact_rcp(gc), 0.0f) : 0.0f;
        float v = var + eps;
        float y = rsqrtf(v);
        float inv_std = y * fmaf(-0.5f * v, y * y, 1.5f);
        ws_final[static_cast<size_t>(slot) * C + blockIdx.x * 4 + tid] = make_float2(gm, inv_std);
    }
}

// Residual-boundary IN Apply (safe in-place out == in0):
//   MODE 1: out = ReLU(in1 + ReLU(IN(in0, st0)))                (standard ResBlock)
//   MODE 2: out = ReLU(IN(in1, st1) + ReLU(IN(in0, st0)))       (downsample ResBlock)
//   MODE 3: out = ReLU(ReLU(IN(in1, st1)) + ReLU(IN(in0, st0))) (layer1.0 fused stem norm1!)
template <int C, int PY, int MODE>
__global__ void __launch_bounds__((C / 8) * PY, 4)
apply_res_in_kernel(
    const __half* in0,
    const __half* __restrict__ in1,
    __half* out,
    const float2* __restrict__ st0,
    const float2* __restrict__ st1,
    int32_t hw)
{
    constexpr int CVEC = C / 8;
    const int tid = threadIdx.x;
    const int tx = (C == 96) ? (tid % 12) : (tid & (CVEC - 1));
    const int ty = (C == 96) ? (tid / 12) : (tid >> ((C == 64) ? 3 : 4));
    const int n = blockIdx.z;

    const float2* f0_ptr = st0 + static_cast<size_t>(n) * C + tx * 8;
    float m0[8], is0[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float2 st = __ldg(f0_ptr + k);
        m0[k] = st.x;
        is0[k] = st.y;
    }

    [[maybe_unused]] float m1[8], is1[8];
    if constexpr (MODE >= 2) {
        const float2* f1_ptr = st1 + static_cast<size_t>(n) * C + tx * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float2 st = __ldg(f1_ptr + k);
            m1[k] = st.x;
            is1[k] = st.y;
        }
    }

    const size_t batch_off = static_cast<size_t>(n) * hw * C;
    const uint4* src0_u4 = reinterpret_cast<const uint4*>(in0 + batch_off);
    const uint4* src1_u4 = reinterpret_cast<const uint4*>(in1 + batch_off);
    uint4* dst_u4 = reinterpret_cast<uint4*>(out + batch_off);

    const int stride = gridDim.x * PY;
    int p = blockIdx.x * PY + ty;

    auto eval_vec = [&](uint4 raw0, uint4 raw1) -> uint4 {
        float x0[8], x1[8], res[8];
        unpack_u4_to_f8(raw0, x0);
        unpack_u4_to_f8(raw1, x1);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float ny = fmaxf(0.0f, (x0[k] - m0[k]) * is0[k]);
            float sk;
            if constexpr (MODE == 1) {
                sk = x1[k];
            } else if constexpr (MODE == 2) {
                sk = (x1[k] - m1[k]) * is1[k];
            } else {
                sk = fmaxf(0.0f, (x1[k] - m1[k]) * is1[k]);
            }
            res[k] = fmaxf(0.0f, sk + ny);
        }
        return pack_f8_to_u4(res);
    };

    for (; p + stride < hw; p += 2 * stride) {
        const size_t idx0 = static_cast<size_t>(p) * CVEC + tx;
        const size_t idx1 = static_cast<size_t>(p + stride) * CVEC + tx;
        uint4 a0 = src0_u4[idx0], b0 = src1_u4[idx0];
        uint4 a1 = src0_u4[idx1], b1 = src1_u4[idx1];
        dst_u4[idx0] = eval_vec(a0, b0);
        dst_u4[idx1] = eval_vec(a1, b1);
    }
    if (p < hw) {
        const size_t idx = static_cast<size_t>(p) * CVEC + tx;
        dst_u4[idx] = eval_vec(src0_u4[idx], src1_u4[idx]);
    }
}

// Helper: CTA-wide epilogue store + zero-atomic FP32 shifted Chan-Welford stats
// Requires: BT = 16 * (BN / 8), out_smem layout [TH * 16][BN_PAD], smem_raw >= 16*BN*8 + 64.
template <int TH, int BN, int BN_PAD, bool FUSE_STATS>
__device__ __forceinline__ void epilogue_store_and_stats(
    uint8_t* smem_raw,
    const __half* out_smem,
    __half* Y_batch,
    float2* ws_stats,
    float* ws_cnt,
    int32_t slot_stats_stride,
    int32_t slot_cnt_stride,
    int bx, int by, int grid_x, int n_idx,
    int H, int W, int Co, int co_base)
{
    constexpr int TW = 16;
    constexpr int BN_VECS = BN / 8;
    const int tid = threadIdx.x;
    const int row_grp = tid / BN_VECS;  // 0..15 (ox_local)
    const int vec = tid - row_grp * BN_VECS;
    const int gx = bx * TW + row_grp;
    const int co_vecs = Co >> 3;
    const int co_base_vec = co_base >> 3;
    uint4* Y_u4 = reinterpret_cast<uint4*>(Y_batch);

    [[maybe_unused]] float anc[FUSE_STATS ? 8 : 1];
    [[maybe_unused]] float s1[FUSE_STATS ? 8 : 1];
    [[maybe_unused]] float s2[FUSE_STATS ? 8 : 1];
    [[maybe_unused]] float anc_c = 0.0f;
    [[maybe_unused]] int32_t valid_rows = 0;

    if constexpr (FUSE_STATS) {
        const uint4 anc_u4 = *reinterpret_cast<const uint4*>(out_smem + vec * 8);
        unpack_u4_to_f8(anc_u4, anc);
        if (tid < BN) {
            anc_c = __half2float(out_smem[tid]);
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            s1[k] = 0.0f;
            s2[k] = 0.0f;
        }
    }

    #pragma unroll
    for (int it = 0; it < TH; ++it) {
        const int gy = by * TH + it;
        if (gy < H && gx < W) {
            const int row = it * 16 + row_grp;
            const uint4 val = *reinterpret_cast<const uint4*>(out_smem + row * BN_PAD + vec * 8);
            Y_u4[(static_cast<size_t>(gy) * W + gx) * co_vecs + co_base_vec + vec] = val;
            if constexpr (FUSE_STATS) {
                float fv[8];
                unpack_u4_to_f8(val, fv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float d = fv[k] - anc[k];
                    s1[k] += d;
                    s2[k] = fmaf(d, d, s2[k]);
                }
                ++valid_rows;
            }
        }
    }

    if constexpr (FUSE_STATS) {
        __syncthreads();
        float2* smem_f2 = reinterpret_cast<float2*>(smem_raw);
        float* smem_cnt = reinterpret_cast<float*>(smem_f2 + 16 * BN);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            smem_f2[row_grp * BN + vec * 8 + k] = make_float2(s1[k], s2[k]);
        }
        if (vec == 0) {
            smem_cnt[row_grp] = static_cast<float>(valid_rows);
        }
        __syncthreads();
        if (tid < BN) {
            float tot_s1 = 0.0f;
            float tot_s2 = 0.0f;
            float tot_c = 0.0f;
            #pragma unroll
            for (int g = 0; g < 16; ++g) {
                const float2 p = smem_f2[g * BN + tid];
                tot_s1 += p.x;
                tot_s2 += p.y;
                tot_c += smem_cnt[g];
            }
            const float inv_c = (tot_c > 0.0f) ? fast_exact_rcp(tot_c) : 0.0f;
            const float mean_cta = anc_c + tot_s1 * inv_c;
            const float m2_cta = fmaxf(tot_s2 - tot_s1 * tot_s1 * inv_c, 0.0f);
            const int cta_xy = by * grid_x + bx;
            ws_stats[static_cast<size_t>(n_idx) * slot_stats_stride + static_cast<size_t>(cta_xy) * Co + co_base + tid] =
                make_float2(mean_cta, m2_cta);
            if (tid == 0 && co_base == 0) {
                ws_cnt[static_cast<size_t>(n_idx) * slot_cnt_stride + cta_xy] = tot_c;
            }
        }
    }
}

// ============================================================================
// 4. Stem Conv1: 7x7 s=2 pad=3 (Ci=3 NHWC3 -> Co=64 HWC8) + Fused IN Pass-1 Stats
//    Input:  X [N, H_in, W_in, 3] FP16
//    Weight: W_c1 [7, 2, 64, 16] FP16 (7 ky x 2 ks x 64 Co x (4 kx * 4 padded ch))
//    Output: Y [N, H_out, W_out, 64] FP16 + CTA partial stats
// ============================================================================

template <int TILES_X>
__global__ void __launch_bounds__(128, 2)
enc_conv1_7x7_s2_stats_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W_c1,
    __half* __restrict__ Y,
    float2* __restrict__ ws_stats,
    float* __restrict__ ws_cnt,
    int32_t slot_stats_stride,
    int32_t slot_cnt_stride,
    int32_t H_in, int32_t W_in,
    int32_t H_out, int32_t W_out)
{
    constexpr int TH = 8;
    constexpr int TW = 16;
    constexpr int BN = 64;
    constexpr int BN_PAD = BN + 8;
    constexpr int IN_H = 2 * TH - 1 + 6;  // 21
    constexpr int IN_W = 2 * TW - 1 + 6;  // 37
    constexpr int IN_W_PAD = 40;
    constexpr size_t W_BYTES = 14 * 64 * 16 * sizeof(__half);  // 28,672 B (persistent across TILES_X!)

    // For TILES_X==1, out_smem reuses smem_raw (total SMEM = 35,392 B, leaving 57 KB L1!).
    // For TILES_X>1, out_smem lives after smem_W so smem_W stays intact across horizontal tiles.
    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half* smem_W = reinterpret_cast<__half*>(smem_raw);
    uint2* smem_in = reinterpret_cast<uint2*>(smem_raw + W_BYTES);
    __half* out_smem = reinterpret_cast<__half*>(TILES_X == 1 ? smem_raw : (smem_raw + W_BYTES));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int bx_grp = blockIdx.x;
    const int by = blockIdx.y;
    const int n_idx = blockIdx.z;

    const __half* X_batch = X + static_cast<size_t>(n_idx) * H_in * W_in * 3;
    __half* Y_batch = Y + static_cast<size_t>(n_idx) * H_out * W_out * 64;

    // Load all 28 KB of W_c1 ONCE per CTA and reuse across TILES_X horizontal tiles!
    const uint32_t smem_W_base = smem_u32(smem_W);
    #pragma unroll
    for (int it = 0; it < 14; ++it) {
        const int idx = it * 128 + tid;
        const int row_all = idx >> 1;
        const int c = idx & 1;
        const int sw_c = c ^ ((row_all >> 2) & 1);
        const uint32_t dst = smem_W_base + static_cast<uint32_t>((row_all * 16 + sw_c * 8) * sizeof(__half));
        cp_async_ca_16(dst, W_c1 + static_cast<size_t>(idx) * 8);
    }
    cp_async_commit();

    const int group_id = lane >> 2;  // 0..7
    const int tid4 = lane & 3;       // 0..3
    const int c_pair = tid4 & 1;
    const int kx_sub = tid4 >> 1;
    const int b_r_base = ((lane >> 4) << 3) | (lane & 7);
    const int b_kc = (lane >> 3) & 1;
    const uint32_t b_lane_off =
        static_cast<uint32_t>((b_r_base * 16 + (b_kc ^ ((b_r_base >> 2) & 1)) * 8) * sizeof(__half));
    const uint32_t* smem_in_u32 = reinterpret_cast<const uint32_t*>(smem_in);

    constexpr int BN_VECS = BN / 8;  // 8
    const int row_grp = tid >> 3;    // 0..15 (ox_local)
    const int vec = tid & 7;         // 0..7
    uint4* Y_u4 = reinterpret_cast<uint4*>(Y_batch);

    float anc[8], s1[8], s2[8];
    float anc_c = 0.0f;
    int32_t valid_rows = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        anc[k] = 0.0f;
        s1[k] = 0.0f;
        s2[k] = 0.0f;
    }

    constexpr int IN_PIX = IN_H * IN_W;  // 777
    const int iy_base = by * 16 - 3;

    #pragma unroll 1
    for (int tx_rep = 0; tx_rep < TILES_X; ++tx_rep) {
        const int bx = bx_grp * TILES_X + tx_rep;
        if (bx * TW >= W_out) break;
        if (tx_rep > 0) {
            __syncthreads();
        }

        const int ix_base = bx * 32 - 3;
        #pragma unroll
        for (int it = 0; it < 7; ++it) {
            const int idx = it * 128 + tid;
            if (idx < IN_PIX) {
                const int sy = idx / IN_W;
                const int sx = idx - sy * IN_W;
                const int iy = iy_base + sy;
                const int ix = ix_base + sx;
                uint2 v = make_uint2(0u, 0u);
                if (static_cast<uint32_t>(iy) < static_cast<uint32_t>(H_in) &&
                    static_cast<uint32_t>(ix) < static_cast<uint32_t>(W_in))
                {
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(
                        X_batch + (static_cast<size_t>(iy) * W_in + ix) * 3);
                    const uint32_t h0 = __ldg(p + 0);
                    const uint32_t h1 = __ldg(p + 1);
                    const uint32_t h2 = __ldg(p + 2);
                    v.x = h0 | (h1 << 16);
                    v.y = h2;
                }
                smem_in[sy * IN_W_PAD + sx] = v;
            }
        }
        if (tx_rep == 0) {
            cp_async_wait<0>();
        }
        __syncthreads();

        float acc[2][8][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 8; ++in)
                acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

        #pragma unroll
        for (int ky = 0; ky < 7; ++ky) {
            const int sy0 = (warp_id * 2 + 0) * 2 + ky;
            const int sy1 = (warp_id * 2 + 1) * 2 + ky;
            const uint32_t* row0 = smem_in_u32 + sy0 * (IN_W_PAD * 2);
            const uint32_t* row1 = smem_in_u32 + sy1 * (IN_W_PAD * 2);

            {
                const int sx_a = 2 * group_id + kx_sub;
                const int sx_b = sx_a + 16;
                const int sx_c = sx_a + 2;
                const int sx_d = sx_b + 2;
                const uint32_t a0_0 = row0[sx_a * 2 + c_pair];
                const uint32_t a0_1 = row0[sx_b * 2 + c_pair];
                const uint32_t a0_2 = row0[sx_c * 2 + c_pair];
                const uint32_t a0_3 = row0[sx_d * 2 + c_pair];
                const uint32_t a1_0 = row1[sx_a * 2 + c_pair];
                const uint32_t a1_1 = row1[sx_b * 2 + c_pair];
                const uint32_t a1_2 = row1[sx_c * 2 + c_pair];
                const uint32_t a1_3 = row1[sx_d * 2 + c_pair];

                const uint32_t w_base = smem_W_base + static_cast<uint32_t>((ky * 2 + 0) * 2048) + b_lane_off;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, w_base + static_cast<uint32_t>(nb * 512));
                    const int n0 = nb * 2;
                    const int n1 = nb * 2 + 1;
                    mma_m16n8k16_f32(acc[0][n0][0], acc[0][n0][1], acc[0][n0][2], acc[0][n0][3], a0_0, a0_1, a0_2, a0_3, b0, b1);
                    mma_m16n8k16_f32(acc[1][n0][0], acc[1][n0][1], acc[1][n0][2], acc[1][n0][3], a1_0, a1_1, a1_2, a1_3, b0, b1);
                    mma_m16n8k16_f32(acc[0][n1][0], acc[0][n1][1], acc[0][n1][2], acc[0][n1][3], a0_0, a0_1, a0_2, a0_3, b2, b3);
                    mma_m16n8k16_f32(acc[1][n1][0], acc[1][n1][1], acc[1][n1][2], acc[1][n1][3], a1_0, a1_1, a1_2, a1_3, b2, b3);
                }
            }
            {
                const int sx_a = 2 * group_id + 4 + kx_sub;
                const int sx_b = sx_a + 16;
                const int sx_c = 2 * group_id + 6;
                const int sx_d = sx_c + 16;
                const uint32_t a0_0 = row0[sx_a * 2 + c_pair];
                const uint32_t a0_1 = row0[sx_b * 2 + c_pair];
                const uint32_t a0_2 = (tid4 < 2) ? row0[sx_c * 2 + c_pair] : 0u;
                const uint32_t a0_3 = (tid4 < 2) ? row0[sx_d * 2 + c_pair] : 0u;
                const uint32_t a1_0 = row1[sx_a * 2 + c_pair];
                const uint32_t a1_1 = row1[sx_b * 2 + c_pair];
                const uint32_t a1_2 = (tid4 < 2) ? row1[sx_c * 2 + c_pair] : 0u;
                const uint32_t a1_3 = (tid4 < 2) ? row1[sx_d * 2 + c_pair] : 0u;

                const uint32_t w_base = smem_W_base + static_cast<uint32_t>((ky * 2 + 1) * 2048) + b_lane_off;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, w_base + static_cast<uint32_t>(nb * 512));
                    const int n0 = nb * 2;
                    const int n1 = nb * 2 + 1;
                    mma_m16n8k16_f32(acc[0][n0][0], acc[0][n0][1], acc[0][n0][2], acc[0][n0][3], a0_0, a0_1, a0_2, a0_3, b0, b1);
                    mma_m16n8k16_f32(acc[1][n0][0], acc[1][n0][1], acc[1][n0][2], acc[1][n0][3], a1_0, a1_1, a1_2, a1_3, b0, b1);
                    mma_m16n8k16_f32(acc[0][n1][0], acc[0][n1][1], acc[0][n1][2], acc[0][n1][3], a0_0, a0_1, a0_2, a0_3, b2, b3);
                    mma_m16n8k16_f32(acc[1][n1][0], acc[1][n1][1], acc[1][n1][2], acc[1][n1][3], a1_0, a1_1, a1_2, a1_3, b2, b3);
                }
            }
        }
        __syncthreads();

        const int col_in = tid4 * 2;
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int r0 = (warp_id * 2 + im) * 16 + group_id;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                const int c0 = in * 8 + col_in;
                *reinterpret_cast<__half2*>(out_smem + r0 * BN_PAD + c0) =
                    __float22half2_rn(make_float2(acc[im][in][0], acc[im][in][1]));
                *reinterpret_cast<__half2*>(out_smem + r1 * BN_PAD + c0) =
                    __float22half2_rn(make_float2(acc[im][in][2], acc[im][in][3]));
            }
        }
        __syncthreads();

        if (tx_rep == 0) {
            const uint4 anc_u4 = *reinterpret_cast<const uint4*>(out_smem + vec * 8);
            unpack_u4_to_f8(anc_u4, anc);
            if (tid < BN) {
                anc_c = __half2float(out_smem[tid]);
            }
        }

        const int gx = bx * TW + row_grp;
        #pragma unroll
        for (int it = 0; it < TH; ++it) {
            const int gy = by * TH + it;
            if (gy < H_out && gx < W_out) {
                const int row = it * 16 + row_grp;
                const uint4 val = *reinterpret_cast<const uint4*>(out_smem + row * BN_PAD + vec * 8);
                Y_u4[(static_cast<size_t>(gy) * W_out + gx) * BN_VECS + vec] = val;
                float fv[8];
                unpack_u4_to_f8(val, fv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float d = fv[k] - anc[k];
                    s1[k] += d;
                    s2[k] = fmaf(d, d, s2[k]);
                }
                ++valid_rows;
            }
        }
    }

    // One CTA-wide shifted Chan-Welford reduction across all TILES_X tiles!
    __syncthreads();
    float2* smem_f2 = reinterpret_cast<float2*>(smem_raw);
    float* smem_cnt = reinterpret_cast<float*>(smem_f2 + 16 * BN);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        smem_f2[row_grp * BN + vec * 8 + k] = make_float2(s1[k], s2[k]);
    }
    if (vec == 0) {
        smem_cnt[row_grp] = static_cast<float>(valid_rows);
    }
    __syncthreads();
    if (tid < BN) {
        float tot_s1 = 0.0f, tot_s2 = 0.0f, tot_c = 0.0f;
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            const float2 p = smem_f2[g * BN + tid];
            tot_s1 += p.x;
            tot_s2 += p.y;
            tot_c += smem_cnt[g];
        }
        const float inv_c = (tot_c > 0.0f) ? fast_exact_rcp(tot_c) : 0.0f;
        const float mean_cta = anc_c + tot_s1 * inv_c;
        const float m2_cta = fmaxf(tot_s2 - tot_s1 * tot_s1 * inv_c, 0.0f);
        const int cta_xy = by * gridDim.x + bx_grp;
        ws_stats[static_cast<size_t>(n_idx) * slot_stats_stride + static_cast<size_t>(cta_xy) * 64 + tid] =
            make_float2(mean_cta, m2_cta);
        if (tid == 0) {
            ws_cnt[static_cast<size_t>(n_idx) * slot_cnt_stride + cta_xy] = tot_c;
        }
    }
}

// ============================================================================
// 5. Layer2.0 Conv1: 3x3 s=2 pad=1 (Ci=64 -> Co=96, 272x480 -> 136x240)
//    + Fused IN Pass-1 Stats (BK=64 2-stage 192T = 6 warps, 9 taps only, 2 CTAs/SM!)
// ============================================================================

__global__ void __launch_bounds__(192, 2)
enc_conv3x3_s2_64to96_stats_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W_packed,  // [9, 96, 64] FP16
    __half* __restrict__ Y,
    float2* __restrict__ ws_stats,
    float* __restrict__ ws_cnt,
    int32_t slot_stats_stride,
    int32_t slot_cnt_stride,
    int32_t H_in, int32_t W_in,
    int32_t H_out, int32_t W_out)
{
    constexpr int TH = 4;
    constexpr int TW = 16;
    constexpr int BM = 64;
    constexpr int BN = 96;
    constexpr int BK = 64;
    constexpr int STAGES = 2;
    constexpr int NTHREADS = 192;
    constexpr int A_STAGE_HALFS = BM * BK;
    constexpr int B_STAGE_HALFS = BN * BK;
    constexpr int A_STAGE_BYTES = A_STAGE_HALFS * 2;
    constexpr int B_STAGE_BYTES = B_STAGE_HALFS * 2;
    constexpr int A_CHUNKS = BM * 8;      // 512
    constexpr int B_CHUNKS = BN * 8;      // 768
    constexpr int A_ITERS = (A_CHUNKS + NTHREADS - 1) / NTHREADS;  // 3
    constexpr int B_ITERS = B_CHUNKS / NTHREADS;                   // 4
    constexpr int PIX_PER_PASS = NTHREADS >> 3;                    // 24

    // 2 * (64 + 96) * 64 * 2 = 40,960 B (2 CTAs/SM = 12 warps/SM!)
    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half* smem_A = reinterpret_cast<__half*>(smem_raw);
    __half* smem_B = smem_A + STAGES * A_STAGE_HALFS;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..5
    const int lane = tid & 31;
    const int warp_m = warp_id / 3; // 0..1 (WM=32 -> 2x16)
    const int warp_n = warp_id % 3; // 0..2 (WN=32 -> 4x8)

    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int n_idx = blockIdx.z;

    const __half* X_batch = X + static_cast<size_t>(n_idx) * H_in * W_in * 64;
    __half* Y_batch = Y + static_cast<size_t>(n_idx) * H_out * W_out * 96;

    const uint32_t smem_A_base = smem_u32(smem_A);
    const uint32_t smem_B_base = smem_u32(smem_B);

    const int a_c = tid & 7;
    const int a_m0 = tid >> 3;
    const int ox_tile = bx * TW;
    const int oy_tile = by * TH;

    uint32_t a_smem_off[A_ITERS];
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        const int m = a_m0 + it * PIX_PER_PASS;
        const int phys_c = a_c ^ (m & 7);
        a_smem_off[it] = static_cast<uint32_t>((m * 8 + phys_c) * 16);
    }

    uint32_t b_smem_off[B_ITERS];
    #pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        const int idx = tid + it * NTHREADS;
        const int row = idx >> 3;
        const int c = idx & 7;
        const int phys_c = c ^ (row & 7);
        b_smem_off[it] = static_cast<uint32_t>((row * 8 + phys_c) * 16);
    }

    auto load_AB_stage = [&](int stage, int tap, int ky, int kx) {
        const uint32_t dst_A = smem_A_base + static_cast<uint32_t>(stage * A_STAGE_BYTES);
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int m = a_m0 + it * PIX_PER_PASS;
            if (m < BM) {
                const int ty_cur = m >> 4;
                const int tx_cur = m & 15;
                const int oy = oy_tile + ty_cur;
                const int ox = ox_tile + tx_cur;
                const int iy = 2 * oy + ky - 1;
                const int ix = 2 * ox + kx - 1;
                const bool valid = (oy < H_out) && (ox < W_out) &&
                    (static_cast<uint32_t>(iy) < static_cast<uint32_t>(H_in)) &&
                    (static_cast<uint32_t>(ix) < static_cast<uint32_t>(W_in));
                const __half* src = valid ? (X_batch + (static_cast<size_t>(iy) * W_in + ix) * 64 + a_c * 8) : X_batch;
                cp_async_ca_16_z(dst_A + a_smem_off[it], src, valid ? 16 : 0);
            }
        }
        const uint32_t dst_B = smem_B_base + static_cast<uint32_t>(stage * B_STAGE_BYTES);
        const __half* w_step = W_packed + static_cast<size_t>(tap) * (BN * BK);
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int idx = tid + it * NTHREADS;
            cp_async_ca_16(dst_B + b_smem_off[it], w_step + idx * 8);
        }
    };

    load_AB_stage(0, 0, 0, 0);
    cp_async_commit();

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    uint32_t b_off0[2];
    {
        const int b_row_local = warp_n * 32 + ((lane >> 4) * 8) + (lane & 7);
        const int b_c_off = (lane >> 3) & 1;
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int rb = b_row_local + np * 16;
            const int phys_c = b_c_off ^ (rb & 7);
            b_off0[np] = static_cast<uint32_t>((rb * 8 + phys_c) * 16);
        }
    }
    uint32_t a_off0[2];
    {
        const int a_row_local = warp_m * 32 + (lane & 15);
        const int a_c_off = lane >> 4;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int ra = a_row_local + mi * 16;
            const int phys_c = a_c_off ^ (ra & 7);
            a_off0[mi] = static_cast<uint32_t>((ra * 8 + phys_c) * 16);
        }
    }

    int p_ky = 0, p_kx = 1;
    int stage = 0;
    #pragma unroll 1
    for (int tap = 0; tap < 9; ++tap) {
        cp_async_wait<0>();
        __syncthreads();

        if (tap + 1 < 9) {
            load_AB_stage(stage ^ 1, tap + 1, p_ky, p_kx);
            cp_async_commit();
            if (++p_kx == 3) { p_kx = 0; ++p_ky; }
        }

        const uint32_t cur_A = smem_A_base + static_cast<uint32_t>(stage * A_STAGE_BYTES);
        const uint32_t cur_B = smem_B_base + static_cast<uint32_t>(stage * B_STAGE_BYTES);

        uint32_t b_frag[2][4][2];
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            ldmatrix_x4(b_frag[0][np * 2 + 0][0], b_frag[0][np * 2 + 0][1],
                        b_frag[0][np * 2 + 1][0], b_frag[0][np * 2 + 1][1],
                        cur_B + b_off0[np]);
        }

        #pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            const int cur = k_sub & 1;
            const int nxt = cur ^ 1;
            if (k_sub < 3) {
                const uint32_t b_xor = static_cast<uint32_t>((k_sub + 1) * 32);
                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    ldmatrix_x4(b_frag[nxt][np * 2 + 0][0], b_frag[nxt][np * 2 + 0][1],
                                b_frag[nxt][np * 2 + 1][0], b_frag[nxt][np * 2 + 1][1],
                                (cur_B + b_off0[np]) ^ b_xor);
                }
            }
            const uint32_t a_xor = static_cast<uint32_t>(k_sub * 32);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, (cur_A + a_off0[mi]) ^ a_xor);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k16_f32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0, a1, a2, a3, b_frag[cur][ni][0], b_frag[cur][ni][1]);
                }
            }
        }

        stage ^= 1;
    }

    __syncthreads();

    constexpr int BN_PAD = BN + 8;
    __half* out_smem = reinterpret_cast<__half*>(smem_raw);
    const int grp = lane >> 2;
    const int col_in = (lane & 3) * 2;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = warp_m * 32 + mi * 16 + grp;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = warp_n * 32 + ni * 8 + col_in;
            *reinterpret_cast<__half2*>(out_smem + r0 * BN_PAD + c0) =
                __float22half2_rn(make_float2(acc[mi][ni][0], acc[mi][ni][1]));
            *reinterpret_cast<__half2*>(out_smem + r1 * BN_PAD + c0) =
                __float22half2_rn(make_float2(acc[mi][ni][2], acc[mi][ni][3]));
        }
    }
    __syncthreads();

    epilogue_store_and_stats<TH, BN, BN_PAD, true>(
        smem_raw, out_smem, Y_batch, ws_stats, ws_cnt,
        slot_stats_stride, slot_cnt_stride,
        bx, by, gridDim.x, n_idx, H_out, W_out, 96, 0);
}

// ============================================================================
// 6. SM89 1x1 Conv (layer2.0/ds s=2, layer3.0/ds s=1, encoder/conv2 + fused
//    prologue ReLU(skip + ReLU(IN(x))) + bias, optional epilogue IN Pass-1 stats)
// ============================================================================

template <int CI, int CO, int STRIDE, bool PROLOGUE_IN_ADD_RELU, bool FUSE_STATS>
__global__ void __launch_bounds__(2 * CO, 2)
enc_conv1x1_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ skip,
    const float2* __restrict__ in_stats,
    const __half* __restrict__ W_packed,   // [CI/32, CO, 32] FP16
    const float* __restrict__ bias,        // [CO] FP32
    __half* __restrict__ Y,
    float2* __restrict__ ws_stats,
    float* __restrict__ ws_cnt,
    int32_t slot_stats_stride,
    int32_t slot_cnt_stride,
    int32_t H_in, int32_t W_in,
    int32_t H_out, int32_t W_out)
{
    static_assert(CI % 32 == 0 && (CO == 96 || CO == 128), "CI%32==0, CO in {96,128}");
    constexpr int TH = 8;
    constexpr int TW = 16;
    constexpr int BM = 128;
    constexpr int BN = CO;
    constexpr int BK = 32;
    constexpr int CI_BLKS = CI / 32;
    constexpr int WARPS_N = CO / 32;       // 3 or 4
    constexpr int NTHREADS = 2 * CO;       // 192 or 256
    constexpr int A_STAGE_HALFS = BM * BK;
    constexpr int B_STAGE_HALFS = BN * BK;
    constexpr int A_STAGE_BYTES = A_STAGE_HALFS * 2;
    constexpr int B_STAGE_BYTES = B_STAGE_HALFS * 2;
    constexpr int A_CHUNKS = BM * 4;       // 512
    constexpr int B_CHUNKS = BN * 4;       // 384 or 512
    constexpr int A_ITERS = (A_CHUNKS + NTHREADS - 1) / NTHREADS;
    constexpr int B_ITERS = B_CHUNKS / NTHREADS;  // always 2
    constexpr int PIX_PER_PASS = NTHREADS >> 2;   // 48 or 64

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half* smem_A = reinterpret_cast<__half*>(smem_raw);
    __half* smem_B = smem_A + 2 * A_STAGE_HALFS;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int n_idx = blockIdx.z;

    const __half* X_batch = X + static_cast<size_t>(n_idx) * H_in * W_in * CI;
    [[maybe_unused]] const __half* S_batch = PROLOGUE_IN_ADD_RELU
        ? (skip + static_cast<size_t>(n_idx) * H_in * W_in * CI) : nullptr;
    [[maybe_unused]] const float2* st_batch = PROLOGUE_IN_ADD_RELU
        ? (in_stats + static_cast<size_t>(n_idx) * CI) : nullptr;
    __half* Y_batch = Y + static_cast<size_t>(n_idx) * H_out * W_out * CO;

    const uint32_t smem_A_base = smem_u32(smem_A);
    const uint32_t smem_B_base = smem_u32(smem_B);

    const int a_c = tid & 3;
    const int a_m0 = tid >> 2;
    const int ox_tile = bx * TW;
    const int oy_tile = by * TH;

    int32_t a_pix_off[A_ITERS];
    uint32_t a_smem_off[A_ITERS];
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        const int m = a_m0 + it * PIX_PER_PASS;
        const int phys_c = a_c ^ ((m >> 1) & 3);
        a_smem_off[it] = static_cast<uint32_t>((m * 4 + phys_c) * 16);
        if (m < BM) {
            const int oy = oy_tile + (m >> 4);
            const int ox = ox_tile + (m & 15);
            const int iy = oy * STRIDE;
            const int ix = ox * STRIDE;
            const bool valid = (oy < H_out) && (ox < W_out) && (iy < H_in) && (ix < W_in);
            a_pix_off[it] = valid ? ((iy * W_in + ix) * CI + a_c * 8) : -1;
        } else {
            a_pix_off[it] = -1;
        }
    }

    uint32_t b_smem_off[B_ITERS];
    #pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        const int idx = tid + it * NTHREADS;
        const int row = idx >> 2;
        const int c = idx & 3;
        const int phys_c = c ^ ((row >> 1) & 3);
        b_smem_off[it] = static_cast<uint32_t>((row * 4 + phys_c) * 16);
    }

    auto load_B_stage = [&](int stage, int ci_blk) {
        const uint32_t dst_B = smem_B_base + static_cast<uint32_t>(stage * B_STAGE_BYTES);
        const __half* w_step = W_packed + static_cast<size_t>(ci_blk) * (BN * BK);
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int idx = tid + it * NTHREADS;
            cp_async_ca_16(dst_B + b_smem_off[it], w_step + idx * 8);
        }
    };

    auto load_A_stage = [&](int stage, int ci_blk) {
        const int ci_off = ci_blk * 32;
        if constexpr (!PROLOGUE_IN_ADD_RELU) {
            const uint32_t dst_A = smem_A_base + static_cast<uint32_t>(stage * A_STAGE_BYTES);
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                const int m = a_m0 + it * PIX_PER_PASS;
                if (m < BM) {
                    const int32_t off = a_pix_off[it];
                    const bool valid = (off >= 0);
                    const __half* src = valid ? (X_batch + off + ci_off) : X_batch;
                    cp_async_ca_16_z(dst_A + a_smem_off[it], src, valid ? 16 : 0);
                }
            }
        } else {
            // 4x-MLP batched LDG.128 before unpack -> IN+Add+ReLU -> STS.128!
            float m_st[8], is_st[8];
            const float2* sp = st_batch + ci_off + a_c * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float2 st = __ldg(sp + k);
                m_st[k] = st.x;
                is_st[k] = st.y;
            }
            uint4 rx_arr[A_ITERS], rs_arr[A_ITERS];
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                const int m = a_m0 + it * PIX_PER_PASS;
                const int32_t off = (m < BM) ? a_pix_off[it] : -1;
                if (off >= 0) {
                    rx_arr[it] = *reinterpret_cast<const uint4*>(X_batch + off + ci_off);
                    rs_arr[it] = *reinterpret_cast<const uint4*>(S_batch + off + ci_off);
                } else {
                    rx_arr[it] = make_uint4(0u, 0u, 0u, 0u);
                    rs_arr[it] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            uint8_t* dst_A_ptr = reinterpret_cast<uint8_t*>(smem_A) + stage * A_STAGE_BYTES;
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                const int m = a_m0 + it * PIX_PER_PASS;
                if (m < BM) {
                    uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
                    if (a_pix_off[it] >= 0) {
                        float fx[8], fs[8], fr[8];
                        unpack_u4_to_f8(rx_arr[it], fx);
                        unpack_u4_to_f8(rs_arr[it], fs);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float ny = fmaxf(0.0f, (fx[k] - m_st[k]) * is_st[k]);
                            fr[k] = fmaxf(0.0f, fs[k] + ny);
                        }
                        out_v = pack_f8_to_u4(fr);
                    }
                    *reinterpret_cast<uint4*>(dst_A_ptr + a_smem_off[it]) = out_v;
                }
            }
        }
    };

    load_B_stage(0, 0);
    if constexpr (!PROLOGUE_IN_ADD_RELU) {
        load_A_stage(0, 0);
    }
    cp_async_commit();
    if constexpr (PROLOGUE_IN_ADD_RELU) {
        load_A_stage(0, 0);
    }

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    uint32_t b_off0[2];
    {
        const int b_row_local = warp_n * 32 + ((lane >> 4) * 8) + (lane & 7);
        const int b_c_off = (lane >> 3) & 1;
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int rb = b_row_local + np * 16;
            const int phys_c = b_c_off ^ ((rb >> 1) & 3);
            b_off0[np] = static_cast<uint32_t>((rb * 4 + phys_c) * 16);
        }
    }
    uint32_t a_off0[4];
    {
        const int a_row_local = warp_m * 64 + (lane & 15);
        const int a_c_off = lane >> 4;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ra = a_row_local + mi * 16;
            const int phys_c = a_c_off ^ ((ra >> 1) & 3);
            a_off0[mi] = static_cast<uint32_t>((ra * 4 + phys_c) * 16);
        }
    }

    #pragma unroll
    for (int ci_blk = 0; ci_blk < CI_BLKS; ++ci_blk) {
        const int stage = ci_blk & 1;
        cp_async_wait<0>();
        __syncthreads();

        if (ci_blk + 1 < CI_BLKS) {
            load_B_stage(stage ^ 1, ci_blk + 1);
            if constexpr (!PROLOGUE_IN_ADD_RELU) {
                load_A_stage(stage ^ 1, ci_blk + 1);
            }
            cp_async_commit();
            if constexpr (PROLOGUE_IN_ADD_RELU) {
                load_A_stage(stage ^ 1, ci_blk + 1);
            }
        }

        const uint32_t cur_A = smem_A_base + static_cast<uint32_t>(stage * A_STAGE_BYTES);
        const uint32_t cur_B = smem_B_base + static_cast<uint32_t>(stage * B_STAGE_BYTES);

        uint32_t b_frag[2][4][2];
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            ldmatrix_x4(b_frag[0][np * 2 + 0][0], b_frag[0][np * 2 + 0][1],
                        b_frag[0][np * 2 + 1][0], b_frag[0][np * 2 + 1][1],
                        cur_B + b_off0[np]);
        }

        #pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            if (k_sub == 0) {
                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    ldmatrix_x4(b_frag[1][np * 2 + 0][0], b_frag[1][np * 2 + 0][1],
                                b_frag[1][np * 2 + 1][0], b_frag[1][np * 2 + 1][1],
                                (cur_B + b_off0[np]) ^ 32u);
                }
            }
            const uint32_t a_xor = static_cast<uint32_t>(k_sub * 32);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, (cur_A + a_off0[mi]) ^ a_xor);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k16_f32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0, a1, a2, a3, b_frag[k_sub][ni][0], b_frag[k_sub][ni][1]);
                }
            }
        }
    }

    __syncthreads();

    constexpr int BN_PAD = BN + 8;
    __half* out_smem = reinterpret_cast<__half*>(smem_raw);
    const int grp = lane >> 2;
    const int col_in = (lane & 3) * 2;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = warp_n * 32 + ni * 8 + col_in;
        const float b0 = __ldg(bias + c0);
        const float b1 = __ldg(bias + c0 + 1);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = warp_m * 64 + mi * 16 + grp;
            const int r1 = r0 + 8;
            *reinterpret_cast<__half2*>(out_smem + r0 * BN_PAD + c0) =
                __float22half2_rn(make_float2(acc[mi][ni][0] + b0, acc[mi][ni][1] + b1));
            *reinterpret_cast<__half2*>(out_smem + r1 * BN_PAD + c0) =
                __float22half2_rn(make_float2(acc[mi][ni][2] + b0, acc[mi][ni][3] + b1));
        }
    }
    __syncthreads();

    epilogue_store_and_stats<TH, BN, BN_PAD, FUSE_STATS>(
        smem_raw, out_smem, Y_batch, ws_stats, ws_cnt,
        slot_stats_stride, slot_cnt_stride,
        bx, by, gridDim.x, n_idx, H_out, W_out, CO, 0);
}

// ============================================================================
// 7. SM89 2D-Halo 3x3 s=1 Conv with optional Prologue IN+ReLU & Epilogue IN Stats
//    Zero OOB pollution: OOB halo pixels are strictly 0.0 (NOT ReLU(-m*is)!).
// ============================================================================

template <int TH, int BN, int MIN_BLOCKS, bool PROLOGUE_IN, bool FUSE_STATS>
__global__ void __launch_bounds__(2 * BN, MIN_BLOCKS)
enc_conv3x3_halo_in_kernel(
    const __half* __restrict__ X,
    const float2* __restrict__ in_stats,
    const __half* __restrict__ W_packed_halo,
    __half* __restrict__ Y,
    float2* __restrict__ ws_stats,
    float* __restrict__ ws_cnt,
    int32_t slot_stats_stride,
    int32_t slot_cnt_stride,
    int32_t H, int32_t W, int32_t Ci, int32_t Co)
{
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

    extern __shared__ __align__(16) uint8_t smem_raw[];
    constexpr size_t A_STAGE_BYTES = HALO_PIX * BK * sizeof(__half);
    constexpr size_t B_STAGE_BYTES = BN * BK * sizeof(__half);
    __half* A_smem = reinterpret_cast<__half*>(smem_raw);
    __half* B_smem = reinterpret_cast<__half*>(smem_raw + 2 * A_STAGE_BYTES);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id / WARPS_N;
    const int wn = warp_id % WARPS_N;

    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int co_tile_shift = (Co == 128 && BN == 64) ? 1 : 0;
    const int co_base = (blockIdx.z & ((1 << co_tile_shift) - 1)) * BN;
    const int n_idx = blockIdx.z >> co_tile_shift;
    const int ci_blks = Ci >> 5;
    const int total_kt = ci_blks * 9;

    const __half* X_batch = X + static_cast<size_t>(n_idx) * H * W * Ci;
    [[maybe_unused]] const float2* st_batch = PROLOGUE_IN ? (in_stats + static_cast<size_t>(n_idx) * Ci) : nullptr;
    __half* Y_batch = Y + static_cast<size_t>(n_idx) * H * W * Co;

    // BT is always a multiple of 4 (128, 192, 256), so vec = (tid + it*BT) & 3 == tid & 3!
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
            const int iy = by * TH + hy - 1;
            const int ix = bx * TW + hx - 1;
            const bool valid = (static_cast<uint32_t>(iy) < static_cast<uint32_t>(H))
                             & (static_cast<uint32_t>(ix) < static_cast<uint32_t>(W));
            a_gmem_off[it] = valid ? ((iy * W + ix) * Ci + a_vec * 8) : -1;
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
    const __half* W_ptr0 = W_packed_halo + static_cast<size_t>(co_base + b_row0) * BK + b_vec * 8;
    const __half* W_ptr1 = W_packed_halo + static_cast<size_t>(co_base + b_row1) * BK + b_vec * 8;
    const int32_t w_kt_stride = Co * BK;

    const uint32_t A_base_saddr = smem_u32(A_smem);
    const uint32_t B_base_saddr = smem_u32(B_smem);

    int ld_ci = 0;
    int ld_tap = 0;

    auto issue_and_advance = [&](int b_stage) {
        const uint32_t b_stage_saddr = B_base_saddr + static_cast<uint32_t>(b_stage * B_STAGE_BYTES);
        cp_async_ca_16(b_stage_saddr + b_smem_off0, W_ptr0);
        cp_async_ca_16(b_stage_saddr + b_smem_off1, W_ptr1);
        if constexpr (!PROLOGUE_IN) {
            if (ld_tap == 0) {
                const int32_t ci_off = ld_ci << 5;
                const uint32_t a_stage_saddr = A_base_saddr + static_cast<uint32_t>((ld_ci & 1) * A_STAGE_BYTES);
                #pragma unroll
                for (int it = 0; it < A_ITERS; ++it) {
                    const int idx = tid + it * BT;
                    if (idx < A_CHUNKS) {
                        const int32_t base_off = a_gmem_off[it];
                        const bool valid = (base_off >= 0);
                        const __half* src = valid ? (X_batch + (base_off + ci_off)) : X_batch;
                        cp_async_cg_16_z(a_stage_saddr + a_smem_off[it], src, valid ? 16 : 0);
                    }
                }
            }
        }
        cp_async_commit();

        if constexpr (PROLOGUE_IN) {
            if (ld_tap == 0) {
                // Overlapped with B cp.async! Exact FP32 ReLU((x - mean) * inv_std)
                // with 2x-batched LDG.128 MLP, OOB halo strictly 0.0 (zero FP16 IN drift!).
                const int32_t ci_off = ld_ci << 5;
                float m_st[8], is_st[8];
                const float2* sp = st_batch + ci_off + a_vec * 8;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float2 st = __ldg(sp + k);
                    m_st[k] = st.x;
                    is_st[k] = st.y;
                }
                auto apply_f32 = [&](uint4 raw) -> uint4 {
                    float fv[8];
                    unpack_u4_to_f8(raw, fv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        fv[k] = fmaxf(0.0f, (fv[k] - m_st[k]) * is_st[k]);
                    }
                    return pack_f8_to_u4(fv);
                };
                uint8_t* a_dst_base = reinterpret_cast<uint8_t*>(A_smem) + (ld_ci & 1) * A_STAGE_BYTES;
                #pragma unroll
                for (int it = 0; it < A_ITERS; it += 2) {
                    const int32_t off0 = a_gmem_off[it];
                    const int32_t off1 = (it + 1 < A_ITERS) ? a_gmem_off[it + 1] : -1;
                    uint4 r0 = (off0 >= 0) ? *reinterpret_cast<const uint4*>(X_batch + (off0 + ci_off)) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 r1 = (off1 >= 0) ? *reinterpret_cast<const uint4*>(X_batch + (off1 + ci_off)) : make_uint4(0u, 0u, 0u, 0u);
                    if (tid + it * BT < A_CHUNKS) {
                        *reinterpret_cast<uint4*>(a_dst_base + a_smem_off[it]) =
                            (off0 >= 0) ? apply_f32(r0) : make_uint4(0u, 0u, 0u, 0u);
                    }
                    if (it + 1 < A_ITERS && (tid + (it + 1) * BT < A_CHUNKS)) {
                        *reinterpret_cast<uint4*>(a_dst_base + a_smem_off[it + 1]) =
                            (off1 >= 0) ? apply_f32(r1) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }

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
    constexpr uint32_t ROW_BYTES = W_HALO * BK * sizeof(__half);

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

                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint32_t a_ks_base = a_rd_base + (a_ldm_kx[kx] ^ (ks ? 32u : 0u)) + static_cast<uint32_t>(ky * ROW_BYTES);
                    const uint32_t b_ks_base = b_rd_base + (b_ldm_base ^ (ks ? 32u : 0u));

                    uint32_t a_frag[IM_TILES][4];
                    #pragma unroll
                    for (int im = 0; im < IM_TILES; ++im) {
                        ldmatrix_x4(a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                                    a_ks_base + static_cast<uint32_t>(im * ROW_BYTES));
                    }
                    uint32_t b_frag[4][2];
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        ldmatrix_x4(b_frag[2 * p][0], b_frag[2 * p][1],
                                    b_frag[2 * p + 1][0], b_frag[2 * p + 1][1],
                                    b_ks_base + static_cast<uint32_t>(p * 1024));
                    }
                    #pragma unroll
                    for (int im = 0; im < IM_TILES; ++im) {
                        #pragma unroll
                        for (int in = 0; in < 4; ++in) {
                            mma_m16n8k16_f32(
                                acc_f[im][in][0], acc_f[im][in][1], acc_f[im][in][2], acc_f[im][in][3],
                                a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                                b_frag[in][0], b_frag[in][1]);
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

    constexpr int BN_PAD = BN + 8;
    __half* out_smem = reinterpret_cast<__half*>(smem_raw);
    const int grp = lane >> 2;
    const int col_in = (lane & 3) * 2;
    #pragma unroll
    for (int im = 0; im < IM_TILES; ++im) {
        const int r0 = (oy_base + im) * 16 + grp;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = wn * 32 + in * 8 + col_in;
            *reinterpret_cast<__half2*>(out_smem + r0 * BN_PAD + c0) =
                __float22half2_rn(make_float2(acc_f[im][in][0], acc_f[im][in][1]));
            *reinterpret_cast<__half2*>(out_smem + r1 * BN_PAD + c0) =
                __float22half2_rn(make_float2(acc_f[im][in][2], acc_f[im][in][3]));
        }
    }
    __syncthreads();

    epilogue_store_and_stats<TH, BN, BN_PAD, FUSE_STATS>(
        smem_raw, out_smem, Y_batch, ws_stats, ws_cnt,
        slot_stats_stride, slot_cnt_stride,
        bx, by, gridDim.x, n_idx, H, W, Co, co_base);
}

// ============================================================================
// Launch Configuration, Workspace Sizing & Full Standalone Encoder1 Pipeline
// ============================================================================

static std::once_flag gInitOnce;

static void set_max_smem_attr(const void* fn, int max_bytes) noexcept {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, max_bytes);
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
}

static void ensure_initialized() noexcept {
    std::call_once(gInitOnce, []() noexcept {
        set_max_smem_attr(reinterpret_cast<const void*>(enc_conv1_7x7_s2_stats_kernel<1>), 40960);
        set_max_smem_attr(reinterpret_cast<const void*>(enc_conv3x3_s2_64to96_stats_kernel), 49152);
        set_max_smem_attr(reinterpret_cast<const void*>(enc_conv1x1_kernel<64, 96, 2, false, true>), 40960);
        set_max_smem_attr(reinterpret_cast<const void*>(enc_conv1x1_kernel<96, 128, 1, false, true>), 40960);
        set_max_smem_attr(reinterpret_cast<const void*>(enc_conv1x1_kernel<128, 128, 1, true, false>), 40960);

        set_max_smem_attr(reinterpret_cast<const void*>(enc_conv3x3_halo_in_kernel<8, 64, 3, true, true>), 49152);
        set_max_smem_attr(reinterpret_cast<const void*>(enc_conv3x3_halo_in_kernel<8, 64, 3, false, true>), 49152);
        set_max_smem_attr(reinterpret_cast<const void*>(enc_conv3x3_halo_in_kernel<4, 96, 3, true, true>), 49152);
        set_max_smem_attr(reinterpret_cast<const void*>(enc_conv3x3_halo_in_kernel<4, 96, 3, false, true>), 49152);
        set_max_smem_attr(reinterpret_cast<const void*>(enc_conv3x3_halo_in_kernel<8, 64, 3, false, false>), 49152);
    });
}

struct EncoderL2Weights {
    const void* conv1_w;           // [7, 2, 64, 16] FP16
    const void* l1_0_c1_w;         // [(64/32)*9, 64, 32] FP16
    const void* l1_0_c2_w;
    const void* l1_1_c1_w;
    const void* l1_1_c2_w;
    const void* l2_0_c1_w;         // [(64/32)*9, 96, 32] FP16 (s=2)
    const void* l2_0_c2_w;         // [(96/32)*9, 96, 32] FP16
    const void* l2_0_ds_w;         // [64/32, 96, 32] FP16
    const float* l2_0_ds_b;        // [96] FP32
    const void* l2_1_c1_w;         // [(96/32)*9, 96, 32] FP16
    const void* l2_1_c2_w;
    const void* l3_0_c1_w;         // [(96/32)*9, 128, 32] FP16
    const void* l3_0_c2_w;         // [(128/32)*9, 128, 32] FP16
    const void* l3_0_ds_w;         // [96/32, 128, 32] FP16
    const float* l3_0_ds_b;        // [128] FP32
    const void* l3_1_c1_w;         // [(128/32)*9, 128, 32] FP16
    const void* l3_1_c2_w;
    const void* conv2_w;           // [128/32, 128, 32] FP16
    const float* conv2_b;          // [128] FP32
    const void* trident_w;         // [(128/32)*9, 128, 32] FP16
    float eps;
};

struct WorkspaceMap {
    size_t buf_bytes;
    size_t slot_stats_bytes;
    size_t slot_cnt_bytes;
    size_t final_slot_bytes;
    size_t total_bytes;
};

static WorkspaceMap compute_workspace_map(int32_t N, int32_t H, int32_t W) noexcept {
    // H=544, W=960 -> H2=272, W2=480 (C=64); H4=136, W4=240 (C=96, 128).
    const int32_t H2 = H / 2;
    const int32_t W2 = W / 2;
    const int32_t H4 = H / 4;
    const int32_t W4 = W / 4;
    const size_t s1 = static_cast<size_t>(N) * H2 * W2 * 64 * sizeof(__half);
    const size_t s3 = static_cast<size_t>(N) * H4 * W4 * 128 * sizeof(__half);
    const size_t buf_bytes = align_up(s1 > s3 ? s1 : s3);

    // Max CTA count across all layers: H2/8 * W2/16 = 34*30 = 1020; at H4/4*W4/16 = 34*15 = 510.
    const size_t xy2 = static_cast<size_t>((W2 + 15) / 16) * static_cast<size_t>((H2 + 7) / 8);
    const size_t xy4 = static_cast<size_t>((W4 + 15) / 16) * static_cast<size_t>((H4 + 3) / 4);
    const size_t max_xy = (xy2 > xy4) ? xy2 : xy4;
    const size_t slot_stats_bytes = align_up(max_xy * 128 * sizeof(float2));
    const size_t slot_cnt_bytes = align_up(max_xy * sizeof(float));
    const size_t final_slot_bytes = align_up(static_cast<size_t>(N) * 128 * sizeof(float2));

    // 3 activation ping-pong buffers + stats/cnt + 3 final stat vectors (stem/s0/s1).
    const size_t total = 3 * buf_bytes +
        static_cast<size_t>(N) * (slot_stats_bytes + slot_cnt_bytes) +
        3 * final_slot_bytes;
    return {buf_bytes, slot_stats_bytes, slot_cnt_bytes, final_slot_bytes, total};
}

template <int TH, int BN, int MIN_BLOCKS, bool PROLOGUE_IN, bool FUSE_STATS>
static inline int32_t launch_halo_3x3(
    const __half* X, const float2* in_stats, const __half* W_w, __half* Y,
    float2* ws_stats, float* ws_cnt, int32_t st_stride, int32_t cnt_stride,
    int32_t N, int32_t H, int32_t W_dim, int32_t Ci, int32_t Co,
    cudaStream_t stream) noexcept
{
    constexpr int HALO_PIX = (TH + 2) * 18;
    constexpr size_t smem = (2 * HALO_PIX * 32 + 2 * BN * 32) * sizeof(__half);
    const int32_t gx = (W_dim + 15) / 16;
    const int32_t gy = (H + TH - 1) / TH;
    const int32_t gz = N * (Co / BN);
    dim3 grid(gx, gy, gz);
    enc_conv3x3_halo_in_kernel<TH, BN, MIN_BLOCKS, PROLOGUE_IN, FUSE_STATS>
        <<<grid, 2 * BN, smem, stream>>>(
            X, in_stats, W_w, Y, ws_stats, ws_cnt, st_stride, cnt_stride, H, W_dim, Ci, Co);
    return gx * gy;
}

template <int C>
static inline void launch_finalize(
    const float2* ws_stats, const float* ws_cnt, float2* ws_final,
    int32_t num_xy, int32_t st_stride, int32_t cnt_stride,
    int32_t N, float eps, cudaStream_t stream) noexcept
{
    dim3 grid(C / 4, 1, N);
    finalize_stats_tree_kernel<C><<<grid, 512, 0, stream>>>(
        ws_stats, ws_cnt, ws_final, num_xy, st_stride, cnt_stride, eps);
}

static cudaError_t run_encoder1_direct_impl(
    const __half* img_nhwc3,
    const EncoderL2Weights* w,
    void* workspace,
    __half* out_fine,
    int32_t N, int32_t H, int32_t W,
    cudaStream_t stream) noexcept
{
    if (!img_nhwc3 || !w || !workspace || !out_fine) return cudaErrorInvalidValue;
    if (N <= 0 || H <= 0 || W <= 0 || (H % 4) != 0 || (W % 4) != 0) return cudaErrorInvalidValue;

    ensure_initialized();

    const int32_t H2 = H / 2, W2 = W / 2, hw2 = H2 * W2;
    const int32_t H4 = H / 4, W4 = W / 4, hw4 = H4 * W4;
    const WorkspaceMap wm = compute_workspace_map(N, H, W);
    const int32_t st_stride = static_cast<int32_t>(wm.slot_stats_bytes / sizeof(float2));
    const int32_t cnt_stride = static_cast<int32_t>(wm.slot_cnt_bytes / sizeof(float));

    uint8_t* ws = static_cast<uint8_t*>(workspace);
    __half* buf_A = reinterpret_cast<__half*>(ws);
    __half* buf_B = reinterpret_cast<__half*>(ws + wm.buf_bytes);
    __half* buf_C = reinterpret_cast<__half*>(ws + 2 * wm.buf_bytes);
    uint8_t* st_base = ws + 3 * wm.buf_bytes;
    float2* ws_stats = reinterpret_cast<float2*>(st_base);
    float* ws_cnt = reinterpret_cast<float*>(st_base + static_cast<size_t>(N) * wm.slot_stats_bytes);
    uint8_t* fin_base = st_base + static_cast<size_t>(N) * (wm.slot_stats_bytes + wm.slot_cnt_bytes);
    float2* fin_0 = reinterpret_cast<float2*>(fin_base);
    float2* fin_1 = reinterpret_cast<float2*>(fin_base + wm.final_slot_bytes);
    float2* fin_2 = reinterpret_cast<float2*>(fin_base + 2 * wm.final_slot_bytes);

    const float eps = w->eps;
    const int32_t G_apply_2 = 240;
    const int32_t G_apply_4 = 120;

    // ------------------------------------------------------------------------
    // Stem: conv1 (7x7 s=2, 3->64, TILES_X=1) -> buf_A + stats -> fin_0 (ws_stem)
    // (encoder/norm1_relu apply is 100% eliminated: fused into l1.0.c1 prologue & l1.0 apply!)
    // ------------------------------------------------------------------------
    {
        constexpr int TILES_X = 1;
        constexpr size_t smem_c1 = 14 * 64 * 16 * sizeof(__half) + 21 * 40 * sizeof(uint2);  // 35,392 B (57 KB L1!)
        const int32_t gx = (W2 + 15) / 16;
        const int32_t gy = (H2 + 7) / 8;
        dim3 grid(gx, gy, N);
        enc_conv1_7x7_s2_stats_kernel<TILES_X><<<grid, 128, smem_c1, stream>>>(
            img_nhwc3, static_cast<const __half*>(w->conv1_w), buf_A,
            ws_stats, ws_cnt, st_stride, cnt_stride, H, W, H2, W2);
        launch_finalize<64>(ws_stats, ws_cnt, fin_0, gx * gy, st_stride, cnt_stride, N, eps, stream);
    }

    // ------------------------------------------------------------------------
    // Layer 1.0 (272x480, C=64, 3-CTA/SM 12w/SM!)
    // ------------------------------------------------------------------------
    {
        const int32_t nxy1 = launch_halo_3x3<8, 64, 3, true, true>(
            buf_A, fin_0, static_cast<const __half*>(w->l1_0_c1_w), buf_B,
            ws_stats, ws_cnt, st_stride, cnt_stride, N, H2, W2, 64, 64, stream);
        launch_finalize<64>(ws_stats, ws_cnt, fin_1, nxy1, st_stride, cnt_stride, N, eps, stream);

        const int32_t nxy2 = launch_halo_3x3<8, 64, 3, true, true>(
            buf_B, fin_1, static_cast<const __half*>(w->l1_0_c2_w), buf_C,
            ws_stats, ws_cnt, st_stride, cnt_stride, N, H2, W2, 64, 64, stream);
        launch_finalize<64>(ws_stats, ws_cnt, fin_2, nxy2, st_stride, cnt_stride, N, eps, stream);

        // MODE 3: x1 = ReLU(ReLU(IN(buf_A, fin_0)) + ReLU(IN(buf_C, fin_2))) -> in-place buf_C
        dim3 grid_a(G_apply_2, 1, N);
        apply_res_in_kernel<64, 32, 3><<<grid_a, 256, 0, stream>>>(
            buf_C, buf_A, buf_C, fin_2, fin_0, hw2);
    }

    // ------------------------------------------------------------------------
    // Layer 1.1 (272x480, C=64, 3-CTA/SM 12w/SM!)  [x1 in buf_C -> x2 in buf_B]
    // ------------------------------------------------------------------------
    {
        const int32_t nxy1 = launch_halo_3x3<8, 64, 3, false, true>(
            buf_C, nullptr, static_cast<const __half*>(w->l1_1_c1_w), buf_A,
            ws_stats, ws_cnt, st_stride, cnt_stride, N, H2, W2, 64, 64, stream);
        launch_finalize<64>(ws_stats, ws_cnt, fin_1, nxy1, st_stride, cnt_stride, N, eps, stream);

        const int32_t nxy2 = launch_halo_3x3<8, 64, 3, true, true>(
            buf_A, fin_1, static_cast<const __half*>(w->l1_1_c2_w), buf_B,
            ws_stats, ws_cnt, st_stride, cnt_stride, N, H2, W2, 64, 64, stream);
        launch_finalize<64>(ws_stats, ws_cnt, fin_2, nxy2, st_stride, cnt_stride, N, eps, stream);

        // MODE 1: x2 = ReLU(buf_C + ReLU(IN(buf_B, fin_2))) -> in-place buf_B
        dim3 grid_a(G_apply_2, 1, N);
        apply_res_in_kernel<64, 32, 1><<<grid_a, 256, 0, stream>>>(
            buf_B, buf_C, buf_B, fin_2, nullptr, hw2);
    }

    // ------------------------------------------------------------------------
    // Layer 2.0 (272x480 C=64 -> 136x240 C=96, stride=2, downsample) [x2 in buf_B -> x3 in buf_C]
    // ------------------------------------------------------------------------
    {
        // conv1 (3x3 s=2, 64->96, BK=64 2-stage): buf_B -> buf_A + stats -> fin_1
        constexpr size_t smem_s2 = 2 * (64 + 96) * 64 * sizeof(__half);  // 40,960 B
        const int32_t gx_s2 = (W4 + 15) / 16;
        const int32_t gy_s2 = (H4 + 3) / 4;
        dim3 grid_s2(gx_s2, gy_s2, N);
        enc_conv3x3_s2_64to96_stats_kernel<<<grid_s2, 192, smem_s2, stream>>>(
            buf_B, static_cast<const __half*>(w->l2_0_c1_w), buf_A,
            ws_stats, ws_cnt, st_stride, cnt_stride, H2, W2, H4, W4);
        launch_finalize<96>(ws_stats, ws_cnt, fin_1, gx_s2 * gy_s2, st_stride, cnt_stride, N, eps, stream);

        // conv2 (3x3 s=1, 96->96, TH=4 BN=96 3 CTAs/SM = 18w/SM, prologue IN+ReLU)
        const int32_t nxy2 = launch_halo_3x3<4, 96, 3, true, true>(
            buf_A, fin_1, static_cast<const __half*>(w->l2_0_c2_w), buf_C,
            ws_stats, ws_cnt, st_stride, cnt_stride, N, H4, W4, 96, 96, stream);
        launch_finalize<96>(ws_stats, ws_cnt, fin_0, nxy2, st_stride, cnt_stride, N, eps, stream);

        // downsample.0 (1x1 s=2 + bias, 64->96): buf_B -> buf_A + stats -> fin_1
        constexpr size_t smem_1x1_96 = 2 * (128 + 96) * 32 * sizeof(__half);
        const int32_t gx_ds = (W4 + 15) / 16;
        const int32_t gy_ds = (H4 + 7) / 8;
        dim3 grid_ds(gx_ds, gy_ds, N);
        enc_conv1x1_kernel<64, 96, 2, false, true><<<grid_ds, 192, smem_1x1_96, stream>>>(
            buf_B, nullptr, nullptr, static_cast<const __half*>(w->l2_0_ds_w), w->l2_0_ds_b, buf_A,
            ws_stats, ws_cnt, st_stride, cnt_stride, H2, W2, H4, W4);
        launch_finalize<96>(ws_stats, ws_cnt, fin_1, gx_ds * gy_ds, st_stride, cnt_stride, N, eps, stream);

        // MODE 2: x3 = ReLU(IN(buf_A, fin_1) + ReLU(IN(buf_C, fin_0))) -> in-place buf_C
        dim3 grid_a(G_apply_4, 1, N);
        apply_res_in_kernel<96, 16, 2><<<grid_a, 192, 0, stream>>>(
            buf_C, buf_A, buf_C, fin_0, fin_1, hw4);
    }

    // ------------------------------------------------------------------------
    // Layer 2.1 (136x240, C=96, TH=4 BN=96 3 CTAs/SM = 18w/SM)  [x3 in buf_C -> x4 in buf_B]
    // ------------------------------------------------------------------------
    {
        const int32_t nxy1 = launch_halo_3x3<4, 96, 3, false, true>(
            buf_C, nullptr, static_cast<const __half*>(w->l2_1_c1_w), buf_A,
            ws_stats, ws_cnt, st_stride, cnt_stride, N, H4, W4, 96, 96, stream);
        launch_finalize<96>(ws_stats, ws_cnt, fin_1, nxy1, st_stride, cnt_stride, N, eps, stream);

        const int32_t nxy2 = launch_halo_3x3<4, 96, 3, true, true>(
            buf_A, fin_1, static_cast<const __half*>(w->l2_1_c2_w), buf_B,
            ws_stats, ws_cnt, st_stride, cnt_stride, N, H4, W4, 96, 96, stream);
        launch_finalize<96>(ws_stats, ws_cnt, fin_0, nxy2, st_stride, cnt_stride, N, eps, stream);

        dim3 grid_a(G_apply_4, 1, N);
        apply_res_in_kernel<96, 16, 1><<<grid_a, 192, 0, stream>>>(
            buf_B, buf_C, buf_B, fin_0, nullptr, hw4);
    }

    // ------------------------------------------------------------------------
    // Layer 3.0 (136x240, 96->128, stride=1, downsample) [x4 in buf_B -> x5 in buf_C]
    // ------------------------------------------------------------------------
    {
        const int32_t nxy1 = launch_halo_3x3<8, 64, 3, false, true>(
            buf_B, nullptr, static_cast<const __half*>(w->l3_0_c1_w), buf_A,
            ws_stats, ws_cnt, st_stride, cnt_stride, N, H4, W4, 96, 128, stream);
        launch_finalize<128>(ws_stats, ws_cnt, fin_1, nxy1, st_stride, cnt_stride, N, eps, stream);

        const int32_t nxy2 = launch_halo_3x3<8, 64, 3, true, true>(
            buf_A, fin_1, static_cast<const __half*>(w->l3_0_c2_w), buf_C,
            ws_stats, ws_cnt, st_stride, cnt_stride, N, H4, W4, 128, 128, stream);
        launch_finalize<128>(ws_stats, ws_cnt, fin_0, nxy2, st_stride, cnt_stride, N, eps, stream);

        // downsample.0 (1x1 s=1 + bias, 96->128): buf_B -> buf_A + stats -> fin_1
        constexpr size_t smem_1x1_128 = 128 * (128 + 8) * sizeof(__half);  // max(32768, 34816) = 34816 B
        const int32_t gx = (W4 + 15) / 16;
        const int32_t gy = (H4 + 7) / 8;
        dim3 grid_1x1(gx, gy, N);
        enc_conv1x1_kernel<96, 128, 1, false, true><<<grid_1x1, 256, smem_1x1_128, stream>>>(
            buf_B, nullptr, nullptr, static_cast<const __half*>(w->l3_0_ds_w), w->l3_0_ds_b, buf_A,
            ws_stats, ws_cnt, st_stride, cnt_stride, H4, W4, H4, W4);
        launch_finalize<128>(ws_stats, ws_cnt, fin_1, gx * gy, st_stride, cnt_stride, N, eps, stream);

        // MODE 2: x5 = ReLU(IN(buf_A, fin_1) + ReLU(IN(buf_C, fin_0))) -> in-place buf_C
        dim3 grid_a(G_apply_4, 1, N);
        apply_res_in_kernel<128, 16, 2><<<grid_a, 256, 0, stream>>>(
            buf_C, buf_A, buf_C, fin_0, fin_1, hw4);
    }

    // ------------------------------------------------------------------------
    // Layer 3.1 (136x240, C=128) + Fused encoder/conv2 (1x1) + trident_conv (3x3)
    // ------------------------------------------------------------------------
    {
        const int32_t nxy1 = launch_halo_3x3<8, 64, 3, false, true>(
            buf_C, nullptr, static_cast<const __half*>(w->l3_1_c1_w), buf_A,
            ws_stats, ws_cnt, st_stride, cnt_stride, N, H4, W4, 128, 128, stream);
        launch_finalize<128>(ws_stats, ws_cnt, fin_1, nxy1, st_stride, cnt_stride, N, eps, stream);

        const int32_t nxy2 = launch_halo_3x3<8, 64, 3, true, true>(
            buf_A, fin_1, static_cast<const __half*>(w->l3_1_c2_w), buf_B,
            ws_stats, ws_cnt, st_stride, cnt_stride, N, H4, W4, 128, 128, stream);
        launch_finalize<128>(ws_stats, ws_cnt, fin_0, nxy2, st_stride, cnt_stride, N, eps, stream);

        // encoder/conv2 (1x1 + bias) fuses l3.1/norm2_add_relu in prologue!
        // Reads buf_B (raw c2) + buf_C (skip x5) + fin_0 -> writes buf_A
        constexpr size_t smem_1x1_128 = 128 * (128 + 8) * sizeof(__half);  // max(32768, 34816) = 34816 B
        const int32_t gx = (W4 + 15) / 16;
        const int32_t gy = (H4 + 7) / 8;
        dim3 grid_1x1(gx, gy, N);
        enc_conv1x1_kernel<128, 128, 1, true, false><<<grid_1x1, 256, smem_1x1_128, stream>>>(
            buf_B, buf_C, fin_0, static_cast<const __half*>(w->conv2_w), w->conv2_b, buf_A,
            nullptr, nullptr, 0, 0, H4, W4, H4, W4);

        // encoder/trident_conv (3x3 s=1, 128->128, 3-CTA/SM): buf_A -> out_fine
        launch_halo_3x3<8, 64, 3, false, false>(
            buf_A, nullptr, static_cast<const __half*>(w->trident_w), out_fine,
            nullptr, nullptr, 0, 0, N, H4, W4, 128, 128, stream);
    }

    return cudaGetLastError();
}

}  // namespace gmfss_prep

extern "C" {

__declspec(dllexport) int32_t encoder_l2_init(void) noexcept {
    gmfss_prep::ensure_initialized();
    return static_cast<int32_t>(cudaGetLastError());
}

__declspec(dllexport) size_t encoder_l2_workspace_bytes(int32_t N, int32_t H, int32_t W) noexcept {
    if (N <= 0 || H <= 0 || W <= 0) return 0;
    return gmfss_prep::compute_workspace_map(N, H, W).total_bytes;
}

__declspec(dllexport) int32_t encoder_l2_run(
    const void* img_nhwc3,
    const gmfss_prep::EncoderL2Weights* weights,
    void* workspace,
    void* out_fine,
    int32_t N, int32_t H, int32_t W,
    void* cuda_stream) noexcept
{
    return static_cast<int32_t>(gmfss_prep::run_encoder1_direct_impl(
        static_cast<const __half*>(img_nhwc3),
        weights,
        workspace,
        static_cast<__half*>(out_fine),
        N, H, W,
        static_cast<cudaStream_t>(cuda_stream)));
}

__declspec(dllexport) int32_t yuv_to_endpoints_1080p(
    const void* src_yuv,
    void* full_out,
    void* half_out,
    void* norm_out,
    int32_t bits,
    int32_t phase16,
    const float* ux0_6,
    const float* ux1_6,
    const float* uy0_6,
    const float* uy1_6,
    void* cuda_stream) noexcept
{
    if (!src_yuv || !full_out || !half_out || !norm_out || !ux0_6 || !ux1_6 || !uy0_6 || !uy1_6) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (bits != 8 && bits != 10) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    gmfss_prep::YuvFilter6 filt;
    for (int k = 0; k < 6; ++k) {
        filt.ux0[k] = ux0_6[k];
        filt.ux1[k] = ux1_6[k];
        filt.uy0[k] = uy0_6[k];
        filt.uy1[k] = uy1_6[k];
    }
    const int32_t scale_int = 1 << (bits - 8);
    const dim3 grid(1920 / 64, 544 / 4, 1);  // (30, 136)
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    if (bits == 8) {
        if (phase16) {
            gmfss_prep::yuv1080_to_endpoints_kernel<uint8_t, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(src_yuv),
                static_cast<__half*>(full_out),
                static_cast<__half*>(half_out),
                static_cast<__half*>(norm_out),
                scale_int, filt);
        } else {
            gmfss_prep::yuv1080_to_endpoints_kernel<uint8_t, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(src_yuv),
                static_cast<__half*>(full_out),
                static_cast<__half*>(half_out),
                static_cast<__half*>(norm_out),
                scale_int, filt);
        }
    } else {
        if (phase16) {
            gmfss_prep::yuv1080_to_endpoints_kernel<uint16_t, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(src_yuv),
                static_cast<__half*>(full_out),
                static_cast<__half*>(half_out),
                static_cast<__half*>(norm_out),
                scale_int, filt);
        } else {
            gmfss_prep::yuv1080_to_endpoints_kernel<uint16_t, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(src_yuv),
                static_cast<__half*>(full_out),
                static_cast<__half*>(half_out),
                static_cast<__half*>(norm_out),
                scale_int, filt);
        }
    }
    return static_cast<int32_t>(cudaGetLastError());
}

__declspec(dllexport) int32_t yuv_to_endpoints(
    const void* src_yuv,
    void* full_out,
    void* half_out,
    void* norm_out,
    int32_t h_out,
    int32_t w_out,
    int32_t h_pad,
    int32_t w_pad,
    int32_t bits,
    int32_t phase16,
    const float* ux0_6,
    const float* ux1_6,
    const float* uy0_6,
    const float* uy1_6,
    void* cuda_stream) noexcept
{
    if (!src_yuv || !full_out || !half_out || !norm_out || !ux0_6 || !ux1_6 || !uy0_6 || !uy1_6) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (bits != 8 && bits != 10) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (h_out < 128 || w_out < 128 || (h_out & 1) != 0 || (w_out & 1) != 0) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (h_pad < h_out || w_pad < w_out || (h_pad & 7) != 0 || (w_pad & 63) != 0) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (h_out == 1080 && w_out == 1920 && h_pad == 1088 && w_pad == 1920) {
        return yuv_to_endpoints_1080p(
            src_yuv, full_out, half_out, norm_out, bits, phase16,
            ux0_6, ux1_6, uy0_6, uy1_6, cuda_stream);
    }

    gmfss_prep::YuvFilter6 filt;
    for (int k = 0; k < 6; ++k) {
        filt.ux0[k] = ux0_6[k];
        filt.ux1[k] = ux1_6[k];
        filt.uy0[k] = uy0_6[k];
        filt.uy1[k] = uy1_6[k];
    }
    const int32_t scale_int = 1 << (bits - 8);
    const dim3 grid(w_pad / 64, h_pad / 8, 1);
    const float scale_y = static_cast<float>(h_out) / static_cast<float>(h_pad);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    if (w_out == w_pad) {
        const bool same_h = (h_out == h_pad);
        auto launch_1dy = [&](auto src_tag) {
            using SrcT = decltype(src_tag);
            if (phase16) {
                if (same_h) {
                    gmfss_prep::yuv1dy_to_endpoints_kernel<SrcT, true, true><<<grid, 256, 0, stream>>>(
                        static_cast<const SrcT*>(src_yuv),
                        static_cast<__half*>(full_out),
                        static_cast<__half*>(half_out),
                        static_cast<__half*>(norm_out),
                        h_out, w_out, h_pad, scale_y, scale_int, filt);
                } else {
                    gmfss_prep::yuv1dy_to_endpoints_kernel<SrcT, true, false><<<grid, 256, 0, stream>>>(
                        static_cast<const SrcT*>(src_yuv),
                        static_cast<__half*>(full_out),
                        static_cast<__half*>(half_out),
                        static_cast<__half*>(norm_out),
                        h_out, w_out, h_pad, scale_y, scale_int, filt);
                }
            } else {
                if (same_h) {
                    gmfss_prep::yuv1dy_to_endpoints_kernel<SrcT, false, true><<<grid, 256, 0, stream>>>(
                        static_cast<const SrcT*>(src_yuv),
                        static_cast<__half*>(full_out),
                        static_cast<__half*>(half_out),
                        static_cast<__half*>(norm_out),
                        h_out, w_out, h_pad, scale_y, scale_int, filt);
                } else {
                    gmfss_prep::yuv1dy_to_endpoints_kernel<SrcT, false, false><<<grid, 256, 0, stream>>>(
                        static_cast<const SrcT*>(src_yuv),
                        static_cast<__half*>(full_out),
                        static_cast<__half*>(half_out),
                        static_cast<__half*>(norm_out),
                        h_out, w_out, h_pad, scale_y, scale_int, filt);
                }
            }
        };
        if (bits == 8) {
            launch_1dy(uint8_t{});
        } else {
            launch_1dy(uint16_t{});
        }
    } else {
        const float scale_x = static_cast<float>(w_out) / static_cast<float>(w_pad);
        auto launch_2d = [&](auto src_tag) {
            using SrcT = decltype(src_tag);
            if (phase16) {
                gmfss_prep::yuv2d_to_endpoints_kernel<SrcT, true><<<grid, 256, 0, stream>>>(
                    static_cast<const SrcT*>(src_yuv),
                    static_cast<__half*>(full_out),
                    static_cast<__half*>(half_out),
                    static_cast<__half*>(norm_out),
                    h_out, w_out, h_pad, w_pad, scale_y, scale_x, scale_int, filt);
            } else {
                gmfss_prep::yuv2d_to_endpoints_kernel<SrcT, false><<<grid, 256, 0, stream>>>(
                    static_cast<const SrcT*>(src_yuv),
                    static_cast<__half*>(full_out),
                    static_cast<__half*>(half_out),
                    static_cast<__half*>(norm_out),
                    h_out, w_out, h_pad, w_pad, scale_y, scale_x, scale_int, filt);
            }
        };
        if (bits == 8) {
            launch_2d(uint8_t{});
        } else {
            launch_2d(uint16_t{});
        }
    }
    return static_cast<int32_t>(cudaGetLastError());
}

__declspec(dllexport) int32_t normalize_rgb_nchw_to_nhwc_fp16(
    const void* rgb,
    void* out_nhwc,
    int32_t B, int32_t H, int32_t W,
    int64_t sb, int64_t sc, int64_t sh, int64_t sw,
    void* cuda_stream) noexcept
{
    if (!rgb || !out_nhwc || B <= 0 || H <= 0 || W <= 0) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    const int32_t hw = H * W;
    const dim3 grid((hw + 255) / 256, B, 1);
    gmfss_prep::normalize_rgb_nchw_to_nhwc_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        static_cast<const __half*>(rgb),
        static_cast<__half*>(out_nhwc),
        H, W, sb, sc, sh, sw);
    return static_cast<int32_t>(cudaGetLastError());
}

}  // extern "C"
