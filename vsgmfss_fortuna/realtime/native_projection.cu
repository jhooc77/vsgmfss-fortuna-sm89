// Reuse the installed implementation's map, accumulation order and dense fallback.
#include "projection.cu"

// Verification entry point: replay the stock 67-channel gathers on the exact
// arrival list produced by project_first, including its dense fallback.
API int gather_reference(const half* packed0, const half* packed1, void* workspace,
                         half* packed_out, int n, cudaStream_t stream) {
    Work work(workspace, n);
    gather<<<dim3((n+127)/128, (67+channel_tile-1)/channel_tile, 2), 128, 0, stream>>>(
        packed0, packed1, work, packed_out, n, 67);
    gather_dense<<<128, 128, 0, stream>>>(packed0, packed1, work, packed_out, n, 67);
    return cudaGetLastError();
}

// Fused RGB gather + endpoint copy in planar 12ch [left, warped_left, warped_right, right].
// Runs BEFORE feature gather_cl while work.primary (33.4 MB) is hot in L2, and eliminates
// the two separate 3.1 MB cudaMemcpyAsync calls.
__global__ void gather_rgb_planar(const half* rgb0, const half* rgb1, Work work, half* image,
                                  int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n)
        return;
    int dir = blockIdx.y;
    const half* src = dir ? rgb1 : rgb0;
    int ep_ch = dir ? 9 : 0;
#pragma unroll
    for (int k = 0; k < 3; ++k)
        image[(size_t)(ep_ch + k) * n + p] = src[(size_t)k * n + p];

    int j = dir * n + p;
    Range range = work.ranges[j];
    if (range.count > dense_threshold)
        return;
    const float* importance = work.importance + dir * n;
    float sum[3] = {}, den = 0.f;
#pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
        if (slot < range.count) {
            Edge e = work.primary[(size_t)(dir * slots + slot) * n + p];
            float z = importance[e.source];
            den += __fmul_rn(z, e.fraction);
#pragma unroll
            for (int k = 0; k < 3; ++k)
                sum[k] += __fmul_rn(float(src[(size_t)k * n + e.source]) * z, e.fraction);
        }
    }
    for (int i = slots; i < range.count; ++i) {
        Edge e = work.extra[range.overflow + i - slots];
        float z = importance[e.source];
        den += __fmul_rn(z, e.fraction);
#pragma unroll
        for (int k = 0; k < 3; ++k)
            sum[k] += __fmul_rn(float(src[(size_t)k * n + e.source]) * z, e.fraction);
    }
    float scale = 1.f / (den + 1.e-7f);
    int warp_ch = dir ? 6 : 3;
#pragma unroll
    for (int k = 0; k < 3; ++k)
        image[(size_t)(warp_ch + k) * n + p] = __float2half_rn(sum[k] * scale);
}

// Fused RGB gather + endpoint pack directly to 16ch HWC8 [left, warped_left, warped_right, right, 0,0,0,0].
__global__ void gather_rgb_hwc8(const half* rgb0, const half* rgb1, Work work, half* image, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n)
        return;
    alignas(16) half out[16];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        out[k] = rgb0[(size_t)k * n + p];
        out[9 + k] = rgb1[(size_t)k * n + p];
    }
#pragma unroll
    for (int k = 12; k < 16; ++k)
        out[k] = __float2half(0.f);

#pragma unroll
    for (int dir = 0; dir < 2; ++dir) {
        const half* src = dir ? rgb1 : rgb0;
        int j = dir * n + p;
        Range range = work.ranges[j];
        int base_ch = dir ? 6 : 3;
        const float* importance = work.importance + dir * n;
        float sum[3] = {}, den = 0.f;
        if (range.count <= slots) {
            Edge ed[slots];
#pragma unroll
            for (int slot = 0; slot < slots; ++slot) {
                if (slot < range.count)
                    ed[slot] = work.primary[(size_t)(dir * slots + slot) * n + p];
            }
            if (range.count >= 2)
                sort_primary_edges_4(ed, range.count);
#pragma unroll
            for (int slot = 0; slot < slots; ++slot) {
                if (slot < range.count) {
                    Edge e = ed[slot];
                    float z = importance[e.source];
                    den += __fmul_rn(z, e.fraction);
#pragma unroll
                    for (int k = 0; k < 3; ++k)
                        sum[k] += __fmul_rn(float(src[(size_t)k * n + e.source]) * z, e.fraction);
                }
            }
        } else {
#pragma unroll
            for (int slot = 0; slot < slots; ++slot) {
                Edge e = work.primary[(size_t)(dir * slots + slot) * n + p];
                float z = importance[e.source];
                den += __fmul_rn(z, e.fraction);
#pragma unroll
                for (int k = 0; k < 3; ++k)
                    sum[k] += __fmul_rn(float(src[(size_t)k * n + e.source]) * z, e.fraction);
            }
            for (int i = slots; i < range.count; ++i) {
                Edge e = work.extra[range.overflow + i - slots];
                float z = importance[e.source];
                den += __fmul_rn(z, e.fraction);
#pragma unroll
                for (int k = 0; k < 3; ++k)
                    sum[k] += __fmul_rn(float(src[(size_t)k * n + e.source]) * z, e.fraction);
            }
        }
        float scale = 1.f / (den + 1.e-7f);
#pragma unroll
        for (int k = 0; k < 3; ++k)
            out[base_ch + k] = __float2half_rn(sum[k] * scale);
    }
    half* dst = image + (size_t)p * 16;
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(out + 8);
}

__global__ void gather_dense_rgb_hwc8(const half* rgb0, const half* rgb1, Work work, half* image,
                                      int n) {
    int jobs = work.dense[0] * 3;
    int lane = threadIdx.x % 32;
    for (int job = (blockIdx.x * blockDim.x + threadIdx.x) / 32; job < jobs;
         job += gridDim.x * blockDim.x / 32) {
        int c = job % 3, j = work.dense[1 + job / 3];
        int dir = j / n, p = j - dir * n;
        Range range = work.ranges[j];
        const half* src = (dir ? rgb1 : rgb0) + (size_t)c * n;
        float den = 0.f, sum = 0.f;
        for (int i = lane; i < range.count; i += 32) {
            Edge e = i < slots ? work.primary[(size_t)(dir * slots + i) * n + p]
                               : work.extra[range.overflow + i - slots];
            float z = work.importance[dir * n + e.source];
            den += __fmul_rn(z, e.fraction);
            sum += __fmul_rn(float(src[e.source]) * z, e.fraction);
        }
#pragma unroll
        for (int stride = 16; stride; stride /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, stride);
            den += __shfl_down_sync(0xffffffff, den, stride);
        }
        if (lane == 0)
            image[(size_t)p * 16 + (dir ? 6 : 3) + c] = __float2half_rn(div_f32_nr(sum, den + 1.e-7f));
    }
}

template <bool activate, bool hwc8_image = false>
int launch_first(const half* rgb0, const half* rgb1, const half* feat0, const half* feat1,
                      const void* flow0, const void* flow1, const void* metric0, const void* metric1,
                      void* workspace, half* image, half* features, int h, int w,
                      int fp32_flow, int fp32_metric, float slope, cudaStream_t stream) {
    const int n = h * w;
    Work work(workspace, n);
    cudaError_t status = cudaMemsetAsync(work.counts, 0, (2ull*n + 3)*sizeof(int), stream);
    if (status != cudaSuccess) return status;
    auto count = fp32_flow ? launch_build<false, float, half> : launch_build<false, half, half>;
    count(flow0, flow1, nullptr, nullptr, work, h, w, stream);
    layout<<<(2*n + 255)/256, 256, 0, stream>>>(work, 2*n);
    auto fill = fp32_flow
        ? (fp32_metric ? launch_build<true, float, float> : launch_build<true, float, half>)
        : (fp32_metric ? launch_build<true, half, float> : launch_build<true, half, half>);
    fill(flow0, flow1, metric0, metric1, work, h, w, stream);
    canonicalize_csr_overflow<<<240, 256, 0, stream>>>(work, n);

    // Run 3ch RGB gather + endpoint pack BEFORE 64ch feature gather_cl while
    // work.primary (33.4 MB), work.ranges, and work.importance are still hot in L2!
    if constexpr (hwc8_image) {
        gather_rgb_hwc8<<<(n + 255)/256, 256, 0, stream>>>(rgb0, rgb1, work, image, n);
    } else {
        gather_rgb_planar<<<dim3((n + 255)/256, 2), 256, 0, stream>>>(rgb0, rgb1, work, image, n);
        gather_dense<<<128, 128, 0, stream>>>(rgb0, rgb1, work, image+3*n, n, 3);
    }

    // GridNet's second binding is all past features followed by all future features.
#ifdef GMFSS_INTERLEAVED
    gather_cl_chunks<activate, 1><<<dim3((n+15)/16, 1, 2), 128, 0, stream>>>(
        feat0, feat1, work, features, n, 64, slope);
#else
    gather<activate><<<dim3((n+127)/128, 64/channel_tile, 2), 128, 0, stream>>>(
        feat0, feat1, work, features, n, 64, slope);
    gather_dense<activate><<<128, 128, 0, stream>>>(feat0, feat1, work, features, n, 64, slope);
#endif
    return cudaGetLastError();
}

API int project_first(const half* rgb0, const half* rgb1, const half* feat0, const half* feat1,
                      const void* flow0, const void* flow1, const void* metric0, const void* metric1,
                      void* workspace, half* image, half* features, int h, int w,
                      int fp32_flow, int fp32_metric, cudaStream_t stream) {
    return launch_first<false, false>(rgb0, rgb1, feat0, feat1, flow0, flow1, metric0, metric1, workspace, image, features, h, w, fp32_flow, fp32_metric, 1.f, stream);
}

API int project_first_head(const half* rgb0, const half* rgb1, const half* feat0, const half* feat1,
                      const void* flow0, const void* flow1, const void* metric0, const void* metric1,
                      void* workspace, half* image, half* features, int h, int w,
                      int fp32_flow, int fp32_metric, float slope, cudaStream_t stream) {
    return launch_first<true, false>(rgb0, rgb1, feat0, feat1, flow0, flow1, metric0, metric1, workspace, image, features, h, w, fp32_flow, fp32_metric, slope, stream);
}

API int project_first_head_hwc8(const half* rgb0, const half* rgb1, const half* feat0, const half* feat1,
                      const void* flow0, const void* flow1, const void* metric0, const void* metric1,
                      void* workspace, half* image, half* features, int h, int w,
                      int fp32_flow, int fp32_metric, float slope, cudaStream_t stream) {
    return launch_first<true, true>(rgb0, rgb1, feat0, feat1, flow0, flow1, metric0, metric1, workspace, image, features, h, w, fp32_flow, fp32_metric, slope, stream);
}

#ifdef GMFSS_INTERLEAVED
// Single-pass multi-chunk gather for L2 (128ch, CHUNKS=2) and L3 (192ch, CHUNKS=3):
// loads work.ranges, work.primary, work.extra, and work.importance ONCE per pixel across all channels.
API int project_head_wide(const half* a, const half* b, const void* f0, const void* f1, const void* m0,
                const void* m1, void* workspace, half* output, int c, int h, int w, int fp32_flow,
                int fp32_metric, float slope, cudaStream_t stream) {
    int n = h * w;
    Work work(workspace, n);
    cudaError_t err = cudaMemsetAsync(work.counts, 0, (2ull * n + 3) * sizeof(int), stream);
    if (err != cudaSuccess)
        return err;
    auto count = fp32_flow ? launch_build<false, float, half> : launch_build<false, half, half>;
    count(f0, f1, nullptr, nullptr, work, h, w, stream);
    layout<<<(2 * n + 255) / 256, 256, 0, stream>>>(work, 2 * n);
    auto fill =
        fp32_flow
            ? (fp32_metric ? launch_build<true, float, float> : launch_build<true, float, half>)
            : (fp32_metric ? launch_build<true, half, float> : launch_build<true, half, half>);
    fill(f0, f1, m0, m1, work, h, w, stream);
    canonicalize_csr_overflow<<<240, 256, 0, stream>>>(work, n);
    if (c == 128) {
        gather_cl_chunks<true, 2><<<dim3((n + 15) / 16, 1, 2), 128, 0, stream>>>(
            a, b, work, output, n, 128, slope);
    } else if (c == 192) {
        gather_cl_chunks<true, 3><<<dim3((n + 15) / 16, 1, 2), 128, 0, stream>>>(
            a, b, work, output, n, 192, slope);
    } else {
        gather_cl_chunks<true, 1><<<dim3((n + 15) / 16, c / 64, 2), 128, 0, stream>>>(
            a, b, work, output, n, c, slope);
    }
    return cudaGetLastError();
}
#endif

// ============================================================================
// Phase C Banded Destination-Pull Projection (0.0 bitwise diff vs full-frame!)
// ============================================================================
__global__ void gather_rgb_hwc8_band(const half* rgb0, const half* rgb1, Work work,
                                     half* image_band, int n, int p_start, int band_n) {
    int p_loc = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_loc >= band_n)
        return;
    int p = p_start + p_loc;
    alignas(16) half out[16];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        out[k] = rgb0[(size_t)k * n + p];
        out[9 + k] = rgb1[(size_t)k * n + p];
    }
#pragma unroll
    for (int k = 12; k < 16; ++k)
        out[k] = __float2half(0.f);

#pragma unroll
    for (int dir = 0; dir < 2; ++dir) {
        const half* src = dir ? rgb1 : rgb0;
        int j = dir * n + p;
        Range range = work.ranges[j];
        int base_ch = dir ? 6 : 3;
        const float* importance = work.importance + dir * n;
        float sum[3] = {}, den = 0.f;
        if (range.count <= slots) {
            Edge ed[slots];
#pragma unroll
            for (int slot = 0; slot < slots; ++slot) {
                if (slot < range.count)
                    ed[slot] = work.primary[(size_t)(dir * slots + slot) * n + p];
            }
            if (range.count >= 2)
                sort_primary_edges_4(ed, range.count);
#pragma unroll
            for (int slot = 0; slot < slots; ++slot) {
                if (slot < range.count) {
                    Edge e = ed[slot];
                    float z = importance[e.source];
                    den += __fmul_rn(z, e.fraction);
#pragma unroll
                    for (int k = 0; k < 3; ++k)
                        sum[k] += __fmul_rn(float(src[(size_t)k * n + e.source]) * z, e.fraction);
                }
            }
        } else {
#pragma unroll
            for (int slot = 0; slot < slots; ++slot) {
                Edge e = work.primary[(size_t)(dir * slots + slot) * n + p];
                float z = importance[e.source];
                den += __fmul_rn(z, e.fraction);
#pragma unroll
                for (int k = 0; k < 3; ++k)
                    sum[k] += __fmul_rn(float(src[(size_t)k * n + e.source]) * z, e.fraction);
            }
            for (int i = slots; i < range.count; ++i) {
                Edge e = work.extra[range.overflow + i - slots];
                float z = importance[e.source];
                den += __fmul_rn(z, e.fraction);
#pragma unroll
                for (int k = 0; k < 3; ++k)
                    sum[k] += __fmul_rn(float(src[(size_t)k * n + e.source]) * z, e.fraction);
            }
        }
        float scale = 1.f / (den + 1.e-7f);
#pragma unroll
        for (int k = 0; k < 3; ++k)
            out[base_ch + k] = __float2half_rn(sum[k] * scale);
    }
    half* dst = image_band + (size_t)p_loc * 16;
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(out + 8);
}

__global__ void gather_dense_rgb_hwc8_band(const half* rgb0, const half* rgb1, Work work,
                                           half* image_band, int n, int p_start, int p_end) {
    int jobs = work.dense[0] * 3;
    int lane = threadIdx.x & 31;
    for (int job = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; job < jobs;
         job += (gridDim.x * blockDim.x) >> 5) {
        int c = job % 3, j = work.dense[1 + job / 3];
        int dir = j / n, p = j - dir * n;
        if (p < p_start || p >= p_end)
            continue;
        Range range = work.ranges[j];
        const half* src = (dir ? rgb1 : rgb0) + (size_t)c * n;
        float den = 0.f, sum = 0.f;
        for (int i = lane; i < range.count; i += 32) {
            Edge e = i < slots ? work.primary[(size_t)(dir * slots + i) * n + p]
                               : work.extra[range.overflow + i - slots];
            float z = work.importance[dir * n + e.source];
            den += __fmul_rn(z, e.fraction);
            sum += __fmul_rn(float(src[e.source]) * z, e.fraction);
        }
#pragma unroll
        for (int stride = 16; stride; stride >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, stride);
            den += __shfl_down_sync(0xffffffff, den, stride);
        }
        if (lane == 0)
            image_band[(size_t)(p - p_start) * 16 + (dir ? 6 : 3) + c] =
                __float2half_rn(div_f32_nr(sum, den + 1.e-7f));
    }
}

API int project_build_csr(const void* f0, const void* f1, const void* m0, const void* m1,
                          void* workspace, int h, int w, int fp32_flow, int fp32_metric,
                          cudaStream_t stream) {
    int n = h * w;
    Work work(workspace, n);
    cudaError_t err = cudaMemsetAsync(work.counts, 0, (2ull * n + 3) * sizeof(int), stream);
    if (err != cudaSuccess)
        return err;
    auto count = fp32_flow ? launch_build<false, float, half> : launch_build<false, half, half>;
    count(f0, f1, nullptr, nullptr, work, h, w, stream);
    layout<<<(2 * n + 255) / 256, 256, 0, stream>>>(work, 2 * n);
    auto fill =
        fp32_flow
            ? (fp32_metric ? launch_build<true, float, float> : launch_build<true, float, half>)
            : (fp32_metric ? launch_build<true, half, float> : launch_build<true, half, half>);
    fill(f0, f1, m0, m1, work, h, w, stream);
    canonicalize_csr_overflow<<<240, 256, 0, stream>>>(work, n);
    return cudaGetLastError();
}

#ifdef GMFSS_INTERLEAVED
API int project_gather_first_band_hwc8(
    const half* rgb0, const half* rgb1, const half* feat0, const half* feat1,
    void* workspace, half* image_band, half* feat_band,
    int h, int w, int y0, int y1, float slope, cudaStream_t stream) {
    if (y0 < 0 || y1 > h || y0 >= y1)
        return cudaErrorInvalidValue;
    int n = h * w;
    int p_start = y0 * w;
    int p_end = y1 * w;
    int band_n = p_end - p_start;
    Work work(workspace, n);
    gather_first_fused_hwc8_band<true><<<(band_n + 15) / 16, 128, 0, stream>>>(
        rgb0, rgb1, feat0, feat1, work, image_band, feat_band, n, p_start, band_n, slope);
    return cudaGetLastError();
}

API int project_gather_feat_band(
    const half* feat0, const half* feat1, void* workspace, half* out_band,
    int c, int h, int w, int y0, int y1, int activate, float slope, cudaStream_t stream) {
    if (y0 < 0 || y1 > h || y0 >= y1)
        return cudaErrorInvalidValue;
    int n = h * w;
    int p_start = y0 * w;
    int p_end = y1 * w;
    int band_n = p_end - p_start;
    Work work(workspace, n);
    if (activate) {
        if (c == 64) {
            gather_cl_chunks_band<true, 1><<<dim3((band_n + 15) / 16, 1, 1), 128, 0, stream>>>(
                feat0, feat1, work, out_band, n, p_start, band_n, 64, slope);
        } else if (c == 128) {
            gather_cl_chunks_band<true, 2><<<dim3((band_n + 15) / 16, 1, 1), 128, 0, stream>>>(
                feat0, feat1, work, out_band, n, p_start, band_n, 128, slope);
        } else if (c == 192) {
            gather_cl_chunks_band<true, 3><<<dim3((band_n + 15) / 16, 1, 1), 128, 0, stream>>>(
                feat0, feat1, work, out_band, n, p_start, band_n, 192, slope);
        } else {
            gather_cl_chunks_band<true, 1><<<dim3((band_n + 15) / 16, c / 64, 1), 128, 0, stream>>>(
                feat0, feat1, work, out_band, n, p_start, band_n, c, slope);
        }
    } else {
        if (c == 64) {
            gather_cl_chunks_band<false, 1><<<dim3((band_n + 15) / 16, 1, 1), 128, 0, stream>>>(
                feat0, feat1, work, out_band, n, p_start, band_n, 64, 1.f);
        } else if (c == 128) {
            gather_cl_chunks_band<false, 2><<<dim3((band_n + 15) / 16, 1, 1), 128, 0, stream>>>(
                feat0, feat1, work, out_band, n, p_start, band_n, 128, 1.f);
        } else if (c == 192) {
            gather_cl_chunks_band<false, 3><<<dim3((band_n + 15) / 16, 1, 1), 128, 0, stream>>>(
                feat0, feat1, work, out_band, n, p_start, band_n, 192, 1.f);
        } else {
            gather_cl_chunks_band<false, 1><<<dim3((band_n + 15) / 16, c / 64, 1), 128, 0, stream>>>(
                feat0, feat1, work, out_band, n, p_start, band_n, c, 1.f);
        }
    }
    return cudaGetLastError();
}
#endif
