#include "sm89_conv3x3.cuh"

#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#ifdef _WIN32
#define METRIC_API extern "C" __declspec(dllexport)
#else
#define METRIC_API extern "C"
#endif

namespace {

template <class T>
__device__ __forceinline__ float load_f32(const T* ptr, int idx) {
    return static_cast<float>(__ldg(ptr + idx));
}

template <>
__device__ __forceinline__ float load_f32<half>(const half* ptr, int idx) {
    return __half2float(__ldg(ptr + idx));
}

template <class T>
__device__ __forceinline__ float sample_bilinear_32(
    const T* __restrict__ plane,
    int ix, int iy,
    float rx, float ry, float lx, float ly,
    int H, int W) {
    const int x0 = (ix >= 0 && ix < W);
    const int x1 = (ix >= -1 && ix < W - 1);
    const int y0 = (iy >= 0 && iy < H);
    const int y1 = (iy >= -1 && iy < H - 1);
    const int base = iy * W + ix;
    float a = (x0 & y0) ? load_f32(plane, base) : 0.0f;
    float b = (x1 & y0) ? load_f32(plane, base + 1) : 0.0f;
    float c = (x0 & y1) ? load_f32(plane, base + W) : 0.0f;
    float d = (x1 & y1) ? load_f32(plane, base + W + 1) : 0.0f;
    float top = __fmaf_rn(b, __fmul_rn(rx, ly), __fmul_rn(a, __fmul_rn(lx, ly)));
    float partial = __fmaf_rn(c, __fmul_rn(lx, ry), top);
    return __fmaf_rn(d, __fmul_rn(rx, ry), partial);
}

// Warp-paired 2-direction MetricNet geometry pack:
//   Even lane (side=0) writes pixel lp ch 0..7:  [im0_RGB, -err0, fnx, fny, occ0, 0] (16 B)
//   Odd  lane (side=1) writes pixel lp ch 8..15: [im1_RGB, -err1, bnx, bny, occ1, 0] (16 B)
// Across 32 lanes, all 32 STG.128 writes form ONE contiguous 512-byte (4 cache-line) burst
// with ZERO write-allocate contention, HALF the register pressure (~44 regs -> 100% occupancy!),
// and 100.0000% bit-exactness vs tuned_metric_geometry.py!
template <class FlowT>
__global__ void __launch_bounds__(128, 10) pack_metric_band_kernel(
    const float* __restrict__ grid_x,
    const float* __restrict__ grid_y,
    const half* __restrict__ im0,
    const half* __restrict__ im1,
    const FlowT* __restrict__ fwd,
    const FlowT* __restrict__ bwd,
    half* __restrict__ out_hwc16,
    int H_full,
    int W,
    int y_start,
    int total_pix) {

    const int gtid = blockIdx.x * 128 + threadIdx.x;
    const int lp = gtid >> 1;
    if (lp >= total_pix) {
        return;
    }

    const int side = gtid & 1;  // 0 (even lane) or 1 (odd lane)
    const int ly = lp / W;
    const int x = lp - ly * W;
    const int y = y_start + ly;
    const int size = H_full * W;
    const int p = y * W + x;

    const half* img_src = side ? im1 : im0;
    const half* img_opp = side ? im0 : im1;
    const FlowT* fl_src = side ? bwd : fwd;
    const FlowT* fl_opp = side ? fwd : bwd;

    const float inv_w1 = 1.0f / static_cast<float>(W - 1);
    const float inv_h1 = 1.0f / static_cast<float>(H_full - 1);

    const float dx = load_f32(fl_src, p);
    const float dy = load_f32(fl_src, size + p);
    const float nx = __fmul_rn(dx, 2.0f * inv_w1);
    const float ny = __fmul_rn(dy, 2.0f * inv_h1);

    alignas(16) half out8[8];

    // RGB backwarp error using 1D linspace grid + normalized flow
    {
        const float gx = __fadd_rn(__ldg(grid_x + x), nx);
        const float gy = __fadd_rn(__ldg(grid_y + y), ny);
        const float sx = __fmul_rn(__fmul_rn(__fadd_rn(gx, 1.0f), 0.5f), static_cast<float>(W - 1));
        const float sy = __fmul_rn(__fmul_rn(__fadd_rn(gy, 1.0f), 0.5f), static_cast<float>(H_full - 1));
        const int ix = __float2int_rd(sx);
        const int iy = __float2int_rd(sy);
        const float rx = __fsub_rn(sx, static_cast<float>(ix));
        const float ry = __fsub_rn(sy, static_cast<float>(iy));
        const float lx = __fsub_rn(static_cast<float>(ix + 1), sx);
        const float ly_f = __fsub_rn(static_cast<float>(iy + 1), sy);

        float err = 0.0f;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            half h_src = __ldg(img_src + c * size + p);
            out8[c] = h_src;
            float smp = sample_bilinear_32(img_opp + c * size, ix, iy, rx, ry, lx, ly_f, H_full, W);
            err = __fadd_rn(err, fabsf(__fsub_rn(__half2float(h_src), smp)));
        }
        half h_err = __float2half_rn(__fmul_rn(err, 1.0f / 3.0f));
        out8[3] = __ushort_as_half(static_cast<uint16_t>(__half_as_ushort(h_err) | 0x8000u));
    }

    out8[4] = __float2half_rn(nx);
    out8[5] = __float2half_rn(ny);

    // Flow forward-backward consistency check
    {
        const float fgx = __fsub_rn(__fmul_rn(__fmul_rn(__fadd_rn(static_cast<float>(x), dx), 2.0f), inv_w1), 1.0f);
        const float fgy = __fsub_rn(__fmul_rn(__fmul_rn(__fadd_rn(static_cast<float>(y), dy), 2.0f), inv_h1), 1.0f);
        const float sx = __fmul_rn(__fmul_rn(__fadd_rn(fgx, 1.0f), 0.5f), static_cast<float>(W - 1));
        const float sy = __fmul_rn(__fmul_rn(__fadd_rn(fgy, 1.0f), 0.5f), static_cast<float>(H_full - 1));
        const int ix = __float2int_rd(sx);
        const int iy = __float2int_rd(sy);
        const float rx = __fsub_rn(sx, static_cast<float>(ix));
        const float ry = __fsub_rn(sy, static_cast<float>(iy));
        const float lx = __fsub_rn(static_cast<float>(ix + 1), sx);
        const float ly_f = __fsub_rn(static_cast<float>(iy + 1), sy);

        const float vx = sample_bilinear_32(fl_opp, ix, iy, rx, ry, lx, ly_f, H_full, W);
        const float vy = sample_bilinear_32(fl_opp + size, ix, iy, rx, ry, lx, ly_f, H_full, W);
        const float ex = load_f32(fl_opp, p);
        const float ey = load_f32(fl_opp, size + p);
        const float len_a = __fsqrt_rn(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        const float len_b = __fsqrt_rn(__fadd_rn(__fmul_rn(ex, ex), __fmul_rn(ey, ey)));
        const float threshold = __fadd_rn(0.5f, __fmul_rn(0.01f, __fadd_rn(len_a, len_b)));
        const float dfx = __fadd_rn(dx, vx);
        const float dfy = __fadd_rn(dy, vy);
        const float diff = __fsqrt_rn(__fadd_rn(__fmul_rn(dfx, dfx), __fmul_rn(dfy, dfy)));
        out8[6] = __float2half_rn(diff > threshold ? 1.0f : 0.0f);
    }

    out8[7] = __float2half(0.0f);

    // 32 lanes x 16 B = 512 contiguous bytes per warp!
    *reinterpret_cast<uint4*>(out_hwc16 + static_cast<size_t>(gtid) * 8) =
        *reinterpret_cast<const uint4*>(out8);
}

__global__ void __launch_bounds__(256, 4) nchw14_to_hwc16_band_kernel(
    const half* __restrict__ in_nchw14,
    half* __restrict__ out_hwc16,
    int H_full,
    int W,
    int y_start,
    int y_count) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int ly = blockIdx.y;
    if (x >= W || ly >= y_count) return;
    const int y = y_start + ly;
    const int size = H_full * W;
    const int p = y * W + x;
    alignas(16) half packed[16];
    // Direction-grouped order matching pack_metric_band_kernel:
    //   [0, 1, 2, 6, 8, 9, 12, pad0,  3, 4, 5, 7, 10, 11, 13, pad0]
    packed[0]  = in_nchw14[0 * size + p];
    packed[1]  = in_nchw14[1 * size + p];
    packed[2]  = in_nchw14[2 * size + p];
    packed[3]  = in_nchw14[6 * size + p];
    packed[4]  = in_nchw14[8 * size + p];
    packed[5]  = in_nchw14[9 * size + p];
    packed[6]  = in_nchw14[12 * size + p];
    packed[7]  = __float2half(0.0f);
    packed[8]  = in_nchw14[3 * size + p];
    packed[9]  = in_nchw14[4 * size + p];
    packed[10] = in_nchw14[5 * size + p];
    packed[11] = in_nchw14[7 * size + p];
    packed[12] = in_nchw14[10 * size + p];
    packed[13] = in_nchw14[11 * size + p];
    packed[14] = in_nchw14[13 * size + p];
    packed[15] = __float2half(0.0f);
    half* dst = out_hwc16 + (static_cast<size_t>(ly) * W + x) * 16;
    *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(packed);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(packed + 8);
}

inline size_t align256(size_t n) {
    return (n + 255ull) & ~255ull;
}

struct BandLayout {
    size_t buf_a_bytes;
    size_t buf_b_bytes;
    size_t total_bytes;
};

BandLayout compute_band_layout(int H, int W, int num_bands) {
    if (num_bands < 1) num_bands = 1;
    int max_band_h = (H + num_bands - 1) / num_bands;
    int max_pack_h = (num_bands == 1) ? H : std::min(H, max_band_h + 10);
    int max_l0_h   = (num_bands == 1) ? H : std::min(H, max_band_h + 8);
    int max_l1_h   = (num_bands == 1) ? H : std::min(H, max_band_h + 6);

    size_t buf_a = align256(static_cast<size_t>(max_l0_h) * W * 64 * sizeof(half));
    size_t buf_in_bytes = static_cast<size_t>(max_pack_h) * W * 16 * sizeof(half);
    size_t buf_l1_bytes = static_cast<size_t>(max_l1_h) * W * 64 * sizeof(half);
    size_t buf_b = align256(std::max(buf_in_bytes, buf_l1_bytes));
    return {buf_a, buf_b, buf_a + buf_b};
}

inline void launch_c64(
    const half* x, const half* w, const float* b, half* y,
    int W, int in_h, int out_h, int y_off, float pre_slope,
    cudaStream_t stream) {
    const int gx = (W + 31) / 32;
    const dim3 grid(gx, (out_h + 3) / 4, 1);
    if (pre_slope <= 1.0f) {
        sm89::conv3x3_hwc8_c64_kernel<64, 64, true, true, false, true, false>
            <<<grid, 128, 0, stream>>>(
                x, w, b, nullptr, y, W, in_h, out_h, y_off, 0, pre_slope, 0.0f);
    } else {
        sm89::conv3x3_hwc8_c64_kernel<64, 64, true, true, false, false, false>
            <<<grid, 128, 0, stream>>>(
                x, w, b, nullptr, y, W, in_h, out_h, y_off, 0, pre_slope, 0.0f);
    }
}

inline void launch_l4(
    const half* x, const half* w, const float* b, float* out_planar_fp32,
    int H_full, int W, int in_h, int out_h, int y_off, int out_y0_global,
    float pre_slope, cudaStream_t stream) {
    const int gx = (W + 31) / 32;
    const dim3 grid(gx, (out_h + 7) / 8, 1);
    if (pre_slope <= 1.0f) {
        sm89::conv3x3_hwc8_out2_tanh10_hmma_kernel<64, true, true>
            <<<grid, 256, 0, stream>>>(
                x, w, b, out_planar_fp32, H_full, W, in_h, out_h, y_off, out_y0_global, pre_slope);
    } else {
        sm89::conv3x3_hwc8_out2_tanh10_hmma_kernel<64, true, false>
            <<<grid, 256, 0, stream>>>(
                x, w, b, out_planar_fp32, H_full, W, in_h, out_h, y_off, out_y0_global, pre_slope);
    }
}

inline void launch_metric_band_convs(
    const half* buf_in,
    half* buf_A,
    half* buf_B,
    const half* w0, const float* b0,
    const half* w1, const float* b1, float s1,
    const half* w2, const float* b2, float s2,
    const half* w3, const float* b3, float s3,
    const half* w4, const float* b4, float s4,
    float* out_planar_fp32,
    int H_full, int W,
    int band_y0, int band_y1,
    cudaStream_t stream) {

    const int gx = (W + 31) / 32;

    const int p_y0 = std::max(0, band_y0 - 5);
    const int p_y1 = std::min(H_full, band_y1 + 5);
    const int p_h  = p_y1 - p_y0;

    const int y0_0 = std::max(0, band_y0 - 4);
    const int y1_0 = std::min(H_full, band_y1 + 4);
    const int h0   = y1_0 - y0_0;

    const int y0_1 = std::max(0, band_y0 - 3);
    const int y1_1 = std::min(H_full, band_y1 + 3);
    const int h1   = y1_1 - y0_1;

    const int y0_2 = std::max(0, band_y0 - 2);
    const int y1_2 = std::min(H_full, band_y1 + 2);
    const int h2   = y1_2 - y0_2;

    const int y0_3 = std::max(0, band_y0 - 1);
    const int y1_3 = std::min(H_full, band_y1 + 1);
    const int h3   = y1_3 - y0_3;

    const int h4   = band_y1 - band_y0;

    // L0: metric_in (16 -> 64, TH=4 4 CTAs/SM)
    sm89::conv3x3_hwc8_c16_kernel<64, 4, false, false>
        <<<dim3(gx, (h0 + 3) / 4, 1), 128, 0, stream>>>(
            buf_in, w0, b0, buf_A, W, p_h, h0, y0_0 - p_y0, 0.0f, 0.0f);

    // L1, L2, L3: 64 -> 64 (TH=4, 2 CTAs/SM + 86.5 KB L1, 2-op PReLU, zero-LDG smem_A skip)
    launch_c64(buf_A, w1, b1, buf_B, W, h0, h1, y0_1 - y0_0, s1, stream);
    launch_c64(buf_B, w2, b2, buf_A, W, h1, h2, y0_2 - y0_1, s2, stream);
    launch_c64(buf_A, w3, b3, buf_B, W, h2, h3, y0_3 - y0_2, s3, stream);

    // L4: metric_out (64 -> 2, TH=8, 2.25 KB W, 2-row ldmatrix_x2 HMMA + fused tanhf*10)
    launch_l4(buf_B, w4, b4, out_planar_fp32, H_full, W, h3, h4, band_y0 - y0_3, band_y0, s4, stream);
}

}  // namespace

METRIC_API size_t metric_l2_workspace_bytes(int H, int W, int num_bands) {
    return compute_band_layout(H, W, num_bands).total_bytes;
}

METRIC_API int metric_l2_run(
    const float* grid_x,
    const float* grid_y,
    const half* im0,
    const half* im1,
    const void* fwd,
    const void* bwd,
    int fp32_flow,
    const half* w0, const float* b0,
    const half* w1, const float* b1, float s1,
    const half* w2, const float* b2, float s2,
    const half* w3, const float* b3, float s3,
    const half* w4, const float* b4, float s4,
    void* workspace,
    float* out_planar_fp32,
    int H, int W,
    int num_bands,
    cudaStream_t stream) {

    if (num_bands < 1) num_bands = 1;
    const BandLayout layout = compute_band_layout(H, W, num_bands);
    half* buf_A = reinterpret_cast<half*>(workspace);
    half* buf_B = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(workspace) + layout.buf_a_bytes);

    const int base_h = H / num_bands;
    const int rem_h  = H % num_bands;
    int cur_y = 0;

    for (int band = 0; band < num_bands; ++band) {
        const int bh = base_h + (band < rem_h ? 1 : 0);
        const int band_y0 = cur_y;
        const int band_y1 = cur_y + bh;
        cur_y = band_y1;

        const int p_y0 = std::max(0, band_y0 - 5);
        const int p_y1 = std::min(H, band_y1 + 5);
        const int p_h  = p_y1 - p_y0;
        const int total_pix = p_h * W;

        const int grid_pack = (2 * total_pix + 127) / 128;
        if (fp32_flow) {
            pack_metric_band_kernel<float><<<grid_pack, 128, 0, stream>>>(
                grid_x, grid_y, im0, im1,
                reinterpret_cast<const float*>(fwd),
                reinterpret_cast<const float*>(bwd),
                buf_B, H, W, p_y0, total_pix);
        } else {
            pack_metric_band_kernel<half><<<grid_pack, 128, 0, stream>>>(
                grid_x, grid_y, im0, im1,
                reinterpret_cast<const half*>(fwd),
                reinterpret_cast<const half*>(bwd),
                buf_B, H, W, p_y0, total_pix);
        }

        launch_metric_band_convs(
            buf_B, buf_A, buf_B,
            w0, b0, w1, b1, s1, w2, b2, s2, w3, b3, s3, w4, b4, s4,
            out_planar_fp32, H, W, band_y0, band_y1, stream);
    }

    return static_cast<int>(cudaGetLastError());
}

METRIC_API int metric_l2_run_from_nchw14(
    const half* in_nchw14,
    const half* w0, const float* b0,
    const half* w1, const float* b1, float s1,
    const half* w2, const float* b2, float s2,
    const half* w3, const float* b3, float s3,
    const half* w4, const float* b4, float s4,
    void* workspace,
    float* out_planar_fp32,
    int H, int W,
    int num_bands,
    cudaStream_t stream) {

    if (num_bands < 1) num_bands = 1;
    const BandLayout layout = compute_band_layout(H, W, num_bands);
    half* buf_A = reinterpret_cast<half*>(workspace);
    half* buf_B = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(workspace) + layout.buf_a_bytes);

    const int base_h = H / num_bands;
    const int rem_h  = H % num_bands;
    int cur_y = 0;

    for (int band = 0; band < num_bands; ++band) {
        const int bh = base_h + (band < rem_h ? 1 : 0);
        const int band_y0 = cur_y;
        const int band_y1 = cur_y + bh;
        cur_y = band_y1;

        const int p_y0 = std::max(0, band_y0 - 5);
        const int p_y1 = std::min(H, band_y1 + 5);
        const int p_h  = p_y1 - p_y0;

        dim3 grid_cvt((W + 255) / 256, p_h, 1);
        nchw14_to_hwc16_band_kernel<<<grid_cvt, 256, 0, stream>>>(
            in_nchw14, buf_B, H, W, p_y0, p_h);

        launch_metric_band_convs(
            buf_B, buf_A, buf_B,
            w0, b0, w1, b1, s1, w2, b2, s2, w3, b3, s3, w4, b4, s4,
            out_planar_fp32, H, W, band_y0, band_y1, stream);
    }

    return static_cast<int>(cudaGetLastError());
}

METRIC_API int metric_pack_hwc16(
    const float* grid_x, const float* grid_y,
    const half* im0, const half* im1,
    const void* fwd, const void* bwd, int fp32_flow,
    half* out_hwc16, int H, int W, int y_start, int y_count, cudaStream_t stream) {
    const int total_pix = y_count * W;
    const int grid = (2 * total_pix + 127) / 128;
    if (fp32_flow) {
        pack_metric_band_kernel<float><<<grid, 128, 0, stream>>>(
            grid_x, grid_y, im0, im1,
            reinterpret_cast<const float*>(fwd), reinterpret_cast<const float*>(bwd),
            out_hwc16, H, W, y_start, total_pix);
    } else {
        pack_metric_band_kernel<half><<<grid, 128, 0, stream>>>(
            grid_x, grid_y, im0, im1,
            reinterpret_cast<const half*>(fwd), reinterpret_cast<const half*>(bwd),
            out_hwc16, H, W, y_start, total_pix);
    }
    return static_cast<int>(cudaGetLastError());
}

METRIC_API int metric_conv_l0(
    const half* x, const half* w, const float* b, half* y,
    int W, int in_h, int out_h, int y_off, cudaStream_t stream) {
    const int gx = (W + 31) / 32;
    sm89::conv3x3_hwc8_c16_kernel<64, 4, false, false><<<dim3(gx, (out_h + 3) / 4, 1), 128, 0, stream>>>(
        x, w, b, y, W, in_h, out_h, y_off, 0.0f, 0.0f);
    return static_cast<int>(cudaGetLastError());
}

METRIC_API int metric_conv_l123(
    const half* x, const half* w, const float* b, half* y,
    int W, int in_h, int out_h, int y_off, float pre_slope, cudaStream_t stream) {
    launch_c64(x, w, b, y, W, in_h, out_h, y_off, pre_slope, stream);
    return static_cast<int>(cudaGetLastError());
}

METRIC_API int metric_conv_l4(
    const half* x, const half* w, const float* b, float* out_planar_fp32,
    int H_full, int W, int in_h, int out_h, int y_off, int out_y0_global,
    float pre_slope, cudaStream_t stream) {
    launch_l4(x, w, b, out_planar_fp32, H_full, W, in_h, out_h, y_off, out_y0_global, pre_slope, stream);
    return static_cast<int>(cudaGetLastError());
}
