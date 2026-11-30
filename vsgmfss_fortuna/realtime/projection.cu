#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// The four most common arrivals are laid out in planes of destination pixels.
// Extras use exact CSR offsets. Neither representation limits flow or occupancy.
constexpr int slots = 4;
constexpr int dense_threshold = 32;
constexpr int channel_tile = 8;

struct Edge {
    int source;
    float fraction;
};

template <class T> __device__ float read_value(const T* p, int i) { return float(p[i]); }

struct Range {
    int count;
    int overflow;
};

struct Work {
    int* counts;
    int* dense;
    int* allocated;
    Range* ranges;
    Edge* primary;
    Edge* extra;
    float* importance;
    size_t bytes;

    Work(void* buffer, int n) {
        // All field starts are multiples of four bytes. The edge and range
        // structures consist of two 32-bit fields and require 4-byte alignment.
        size_t pos = 0;
        auto take = [&](size_t size) {
            auto address = reinterpret_cast<uintptr_t>(buffer) + pos;
            pos += size;
            return reinterpret_cast<void*>(address);
        };
        counts = (int*)take(2ull * n * sizeof(int));
        allocated = (int*)take(sizeof(int));
        dense = (int*)take((1ull + (8ull * n) / (dense_threshold + 1)) * sizeof(int));
        ranges = (Range*)take(2ull * n * sizeof(Range));
        primary = (Edge*)take(8ull * n * sizeof(Edge));
        extra = (Edge*)take(8ull * n * sizeof(Edge));
        importance = (float*)take(2ull * n * sizeof(float));
        bytes = pos;
    }
};

template <bool fill, class Flow, class Metric>
__global__ void build(const Flow* f0, const Flow* f1, const Metric* m0, const Metric* m1, Work work,
                      int h, int w) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int n = h * w, dir = blockIdx.y;
    if (p >= n)
        return;
    const Flow* flow = dir ? f1 : f0;
    float x = p % w + read_value(flow, p);
    float y = p / w + read_value(flow, n + p);
    if (!(x > -1.f && y > -1.f && x < w && y < h))
        return;
    int ix = __float2int_rd(x), iy = __float2int_rd(y);
    float dx = x - ix, dy = y - iy;
    if constexpr (fill)
        work.importance[dir * n + p] = __expf(read_value(dir ? m1 : m0, p));
#pragma unroll
    for (int row = 0; row < 2; ++row) {
#pragma unroll
        for (int col = 0; col < 2; ++col) {
            int xx = ix + col, yy = iy + row;
            float fraction = (col ? dx : 1.f - dx) * (row ? dy : 1.f - dy);
            if ((unsigned)xx >= w || (unsigned)yy >= h || fraction == 0.f)
                continue;
            int dest = yy * w + xx, j = dir * n + dest;
            if constexpr (fill) {
                int rank = atomicSub(work.counts + j, 1) - 1;
                Edge e = {p, fraction};
                if (rank < slots)
                    work.primary[(dir * slots + rank) * n + dest] = e;
                else
                    work.extra[work.ranges[j].overflow + rank - slots] = e;
            } else {
                atomicAdd(work.counts + j, 1);
            }
        }
    }
}

// Reserve contiguous spill space only for pixels that need it.
__global__ void layout(Work work, int pixels) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= pixels)
        return;
    int count = work.counts[j];
    int offset = count > slots ? atomicAdd(work.allocated, count - slots) : 0;
    work.ranges[j] = {count, offset};
    if (count > dense_threshold)
        work.dense[1 + atomicAdd(work.dense, 1)] = j;
}

template <int K>
__device__ __forceinline__ void accumulate(const half* src, const float* importance, Edge e, int n,
                                           int c, int channels, float (&sum)[K], float& den) {
    float z = importance[e.source];
    den += __fmul_rn(z, e.fraction);
#pragma unroll
    for (int k = 0; k < K; ++k) {
        if (c + k < channels) {
            float weighted = float(src[(c + k) * n + e.source]) * z;
            sum[k] += __fmul_rn(weighted, e.fraction);
        }
    }
}

// Preserve the original FP16 rounding before applying the learned GridNet slope.
template <bool activate>
__device__ __forceinline__ half projected_value(float value, float slope) {
    half rounded = __float2half_rn(value);
    if constexpr (activate)
        return __hlt(rounded, __float2half(0.f)) ? __hmul(rounded, __float2half(slope)) : rounded;
    return rounded;
}

template <bool activate = false>
__global__ void gather(const half* a, const half* b, Work work, half* output, int n, int channels, float slope = 1.f) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n)
        return;
    int dir = blockIdx.z, c = blockIdx.y * channel_tile, j = dir * n + p;
    Range range = work.ranges[j];
    if (range.count > dense_threshold)
        return;
    const half* src = dir ? b : a;
    const float* importance = work.importance + dir * n;
    float sum[channel_tile] = {}, den = 0.f;
#pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
        if (slot < range.count) {
            Edge e = work.primary[(dir * slots + slot) * n + p];
            accumulate(src, importance, e, n, c, channels, sum, den);
        }
    }
    for (int i = slots; i < range.count; ++i) {
        Edge e = work.extra[range.overflow + i - slots];
        accumulate(src, importance, e, n, c, channels, sum, den);
    }
    float scale = 1.f / (den + 1.e-7f);
#pragma unroll
    for (int k = 0; k < channel_tile; ++k)
        if (c + k < channels)
            output[((dir * channels + c + k) * n) + p] = projected_value<activate>(sum[k] * scale, slope);
}

// One warp reduces a channel at a heavily oversubscribed destination.
// This covers e.g. all source pixels landing on a single point.
template <bool activate = false, bool interleaved = false>
__global__ void gather_dense(const half* a, const half* b, Work work, half* output, int n,
                             int channels, float slope = 1.f) {
    int jobs = work.dense[0] * channels;
    int lane = threadIdx.x % 32;
    for (int job = (blockIdx.x * blockDim.x + threadIdx.x) / 32; job < jobs;
         job += gridDim.x * blockDim.x / 32) {
        int c = job % channels, j = work.dense[1 + job / channels];
        int dir = j / n, p = j - dir * n;
        Range range = work.ranges[j];
        const half* src = (dir ? b : a) + (interleaved ? c : c*n);
        float den = 0.f, sum = 0.f;
        for (int i = lane; i < range.count; i += 32) {
            Edge e = i < slots ? work.primary[(dir * slots + i) * n + p]
                               : work.extra[range.overflow + i - slots];
            float z = work.importance[dir * n + e.source];
            den += __fmul_rn(z, e.fraction);
            sum += __fmul_rn(float(src[interleaved ? e.source * channels : e.source]) * z, e.fraction);
        }
#pragma unroll
        for (int stride = 16; stride; stride /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, stride);
            den += __shfl_down_sync(0xffffffff, den, stride);
        }
        if (lane == 0)
            output[interleaved ? (2*p+dir)*channels+c : (dir*channels+c)*n+p] = projected_value<activate>(sum / (den + 1.e-7f), slope);
    }
}

#ifdef GMFSS_INTERLEAVED
#include "interleaved_gather.cuh"
#endif

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

template <bool fill, class F, class M>
void launch_build(const void* f0, const void* f1, const void* m0, const void* m1, Work work, int h,
                  int w, cudaStream_t stream) {
    build<fill><<<dim3((h * w + 255) / 256, 2), 256, 0, stream>>>(
        (const F*)f0, (const F*)f1, (const M*)m0, (const M*)m1, work, h, w);
}

API size_t workspace_bytes(int n) { return Work(nullptr, n).bytes; }

template <bool activate>
int launch_projection(const half* a, const half* b, const void* f0, const void* f1, const void* m0,
                const void* m1, void* workspace, half* output, int c, int h, int w, int fp32_flow,
                int fp32_metric, float slope, cudaStream_t stream) {
    int n = h * w;
    Work work(workspace, n);
    // Counts, the spill allocator and the dense queue length are adjacent.
    cudaError_t err = cudaMemsetAsync(work.counts, 0, (2ull * n + 2) * sizeof(int), stream);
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
#ifdef GMFSS_INTERLEAVED
    gather_cl<activate><<<dim3((n + 15) / 16, c / 64, 2), 128, 0, stream>>>(
        a, b, work, output, n, c, slope);
    gather_dense<activate,true><<<128, 128, 0, stream>>>(a, b, work, output, n, c, slope);
#else
    gather<activate><<<dim3((n + 127) / 128, (c + channel_tile - 1) / channel_tile, 2), 128, 0, stream>>>(
        a, b, work, output, n, c, slope);
    gather_dense<activate><<<128, 128, 0, stream>>>(a, b, work, output, n, c, slope);
#endif
    return cudaGetLastError();
}

API int project(const half* a, const half* b, const void* f0, const void* f1, const void* m0,
                const void* m1, void* workspace, half* output, int c, int h, int w, int fp32_flow,
                int fp32_metric, cudaStream_t stream) {
    return launch_projection<false>(a, b, f0, f1, m0, m1, workspace, output, c, h, w, fp32_flow, fp32_metric, 1.f, stream);
}

API int project_head(const half* a, const half* b, const void* f0, const void* f1, const void* m0,
                const void* m1, void* workspace, half* output, int c, int h, int w, int fp32_flow,
                int fp32_metric, float slope, cudaStream_t stream) {
    return launch_projection<true>(a, b, f0, f1, m0, m1, workspace, output, c, h, w, fp32_flow, fp32_metric, slope, stream);
}
