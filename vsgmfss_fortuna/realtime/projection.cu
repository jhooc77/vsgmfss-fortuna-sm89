#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// The four most common arrivals are laid out in planes of destination pixels.
// Extras use exact CSR offsets. Neither representation limits flow or occupancy.
constexpr int slots = 4;
constexpr int dense_threshold = 32;
constexpr int channel_tile = 8;

struct __align__(8) Edge {
    int source;
    float fraction;
};

template <class T> __device__ float read_value(const T* p, int i) { return float(p[i]); }

struct __align__(8) Range {
    int count;
    int overflow;
};

struct Work {
    int* counts;
    int* allocated;
    int* overflow_count;
    int* dense;
    int* overflow_list;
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
        auto align16 = [&]() { pos = (pos + 15ull) & ~15ull; };
        counts = (int*)take(2ull * n * sizeof(int));
        allocated = (int*)take(sizeof(int));
        overflow_count = (int*)take(sizeof(int));
        dense = (int*)take((1ull + (8ull * n) / (dense_threshold + 1)) * sizeof(int));
        overflow_list = (int*)take(((8ull * n) / (slots + 1) + 1ull) * sizeof(int));
        align16();
        ranges = (Range*)take(2ull * n * sizeof(Range));
        align16();
        primary = (Edge*)take(8ull * n * sizeof(Edge));
        align16();
        extra = (Edge*)take(8ull * n * sizeof(Edge));
        align16();
        importance = (float*)take(2ull * n * sizeof(float));
        bytes = pos;
    }
};

template <bool fill, class Flow, class Metric>
__global__ void build(const Flow* f0, const Flow* f1, const Metric* m0, const Metric* m1, Work work,
                      int h, int w) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= w || py >= h)
        return;
    int n = h * w, dir = blockIdx.z;
    int p = py * w + px;
    const Flow* flow = dir ? f1 : f0;
    float x = px + read_value(flow, p);
    float y = py + read_value(flow, n + p);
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
                    work.primary[(size_t)(dir * slots + rank) * n + dest] = e;
                else
                    work.extra[work.ranges[j].overflow + rank - slots] = e;
            } else {
                atomicAdd(work.counts + j, 1);
            }
        }
    }
}

// Reserve contiguous spill space only for pixels that need it (warp-aggregated atomics -> 32x less contention!).
__global__ void layout(Work work, int pixels) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    bool active = (j < pixels);
    int count = active ? work.counts[j] : 0;
    bool is_ovf = active && (count > slots);
    int need = is_ovf ? (count - slots) : 0;

    // Warp prefix sum for extra spill allocation & overflow queue compaction
    unsigned ovf_mask = __ballot_sync(0xffffffffu, is_ovf);
    int offset = 0;
    if (ovf_mask != 0u) {
        int extra_scan = need;
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            int up = __shfl_up_sync(0xffffffffu, extra_scan, s);
            if (lane >= s) extra_scan += up;
        }
        int warp_extra_base = 0;
        int warp_ovf_base = 0;
        if (lane == 31) {
            warp_extra_base = atomicAdd(work.allocated, extra_scan);
            warp_ovf_base = atomicAdd(work.overflow_count, __popc(ovf_mask));
        }
        warp_extra_base = __shfl_sync(0xffffffffu, warp_extra_base, 31);
        warp_ovf_base = __shfl_sync(0xffffffffu, warp_ovf_base, 31);
        if (is_ovf) {
            offset = warp_extra_base + (extra_scan - need);
            int q_pos = warp_ovf_base + __popc(ovf_mask & ((1u << lane) - 1u));
            work.overflow_list[q_pos] = j;
        }
    }
    if (active) {
        work.ranges[j] = {count, offset};
        if (count > dense_threshold)
            work.dense[1 + atomicAdd(work.dense, 1)] = j;
    }
}

// 8-lane sub-warp (4 overflow pixels/warp!) 3-step (6-shuffle) bitonic sort for cnt <= 8 (~97% of overflows!).
// Zero SMEM, zero LDL/STL, 0B spill; falls back to lane-0 insertion sort only when cnt > 8.
__global__ void __launch_bounds__(256, 4)
canonicalize_csr_overflow(Work work, int n) {
    int total = *work.overflow_count;
    int total_pad = (total + 3) & ~3;
    int sub_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    int num_subs = (gridDim.x * blockDim.x) >> 3;
    int lane8 = threadIdx.x & 7;

    for (int qi = sub_id; qi < total_pad; qi += num_subs) {
        bool active = (qi < total);
        int cnt = 0;
        Edge* prim0 = nullptr;
        Edge* ext = nullptr;
        if (active) {
            int j = work.overflow_list[qi];
            int dir = (j >= n) ? 1 : 0;
            int p = dir ? (j - n) : j;
            Range r = work.ranges[j];
            cnt = r.count;
            prim0 = work.primary + (size_t)dir * slots * n + p;
            ext = work.extra + r.overflow;
        }

        int key = 0x7fffffff;
        float frac = 0.f;
        bool fast = active && (cnt <= 8);
        if (fast && lane8 < cnt) {
            Edge e = (lane8 < slots) ? prim0[(size_t)lane8 * n] : ext[lane8 - slots];
            key = e.source;
            frac = e.fraction;
        }
#pragma unroll
        for (int k = 2; k <= 8; k <<= 1) {
#pragma unroll
            for (int s = k >> 1; s > 0; s >>= 1) {
                int o_key = __shfl_xor_sync(0xffffffffu, key, s);
                float o_frac = __shfl_xor_sync(0xffffffffu, frac, s);
                bool asc = ((lane8 & k) == 0);
                bool swap = ((lane8 & s) == 0) ? (asc ? (key > o_key) : (key < o_key))
                                               : (asc ? (key < o_key) : (key > o_key));
                if (swap) {
                    key = o_key;
                    frac = o_frac;
                }
            }
        }
        if (fast && lane8 < cnt) {
            Edge e = {key, frac};
            if (lane8 < slots) prim0[(size_t)lane8 * n] = e;
            else ext[lane8 - slots] = e;
        } else if (active && cnt > 8 && lane8 == 0) {
            auto rd = [&](int idx) -> Edge {
                return (idx < slots) ? prim0[(size_t)idx * n] : ext[idx - slots];
            };
            auto wr = [&](int idx, Edge v) {
                if (idx < slots) prim0[(size_t)idx * n] = v;
                else ext[idx - slots] = v;
            };
            for (int i = 1; i < cnt; ++i) {
                Edge ek = rd(i);
                int k = i - 1;
                while (k >= 0) {
                    Edge cur = rd(k);
                    if (cur.source <= ek.source) break;
                    wr(k + 1, cur);
                    --k;
                }
                if (k + 1 != i) wr(k + 1, ek);
            }
        }
    }
}

__device__ __forceinline__ void sort_primary_edges_4(Edge (&ed)[4], int cnt) {
    auto cswap = [](Edge& a, Edge& b) {
        if (a.source > b.source) {
            Edge t = a; a = b; b = t;
        }
    };
    if (cnt == 2) {
        cswap(ed[0], ed[1]);
    } else if (cnt == 3) {
        cswap(ed[0], ed[1]); cswap(ed[1], ed[2]); cswap(ed[0], ed[1]);
    } else if (cnt == 4) {
        cswap(ed[0], ed[1]); cswap(ed[2], ed[3]);
        cswap(ed[0], ed[2]); cswap(ed[1], ed[3]);
        cswap(ed[1], ed[2]);
    }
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

__device__ __forceinline__ float rcp_f32_nr(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    y = __fmaf_rn(y, __fmaf_rn(-x, y, 1.0f), y);
    y = __fmaf_rn(y, __fmaf_rn(-x, y, 1.0f), y);
    return y;
}

__device__ __forceinline__ float div_f32_nr(float num, float den) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(den));
    y = __fmaf_rn(y, __fmaf_rn(-den, y, 1.0f), y);
    float q = __fmul_rn(num, y);
    return __fmaf_rn(y, __fmaf_rn(-den, q, num), q);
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
            if (slot < range.count)
                accumulate(src, importance, ed[slot], n, c, channels, sum, den);
        }
    } else {
#pragma unroll
        for (int slot = 0; slot < slots; ++slot) {
            Edge e = work.primary[(size_t)(dir * slots + slot) * n + p];
            accumulate(src, importance, e, n, c, channels, sum, den);
        }
        for (int i = slots; i < range.count; ++i) {
            Edge e = work.extra[range.overflow + i - slots];
            accumulate(src, importance, e, n, c, channels, sum, den);
        }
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
            Edge e = i < slots ? work.primary[(size_t)(dir * slots + i) * n + p]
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
            output[interleaved ? (2*p+dir)*channels+c : (dir*channels+c)*n+p] = projected_value<activate>(div_f32_nr(sum, den + 1.e-7f), slope);
    }
}

// Banded dense fallback: only commits dense pixels falling inside [p_start, p_end)
// directly into the L2-resident band output buffer at local pixel index (p - p_start).
template <bool activate = false, bool interleaved = false>
__global__ void gather_dense_band(const half* a, const half* b, Work work, half* output, int n,
                                  int p_start, int p_end, int channels, float slope = 1.f) {
    int jobs = work.dense[0] * channels;
    int lane = threadIdx.x & 31;
    int band_n = p_end - p_start;
    for (int job = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; job < jobs;
         job += (gridDim.x * blockDim.x) >> 5) {
        int c = job % channels, j = work.dense[1 + job / channels];
        int dir = j / n, p = j - dir * n;
        if (p < p_start || p >= p_end)
            continue;
        Range range = work.ranges[j];
        const half* src = (dir ? b : a) + (interleaved ? c : c * n);
        float den = 0.f, sum = 0.f;
        for (int i = lane; i < range.count; i += 32) {
            Edge e = i < slots ? work.primary[(size_t)(dir * slots + i) * n + p]
                               : work.extra[range.overflow + i - slots];
            float z = work.importance[dir * n + e.source];
            den += __fmul_rn(z, e.fraction);
            sum += __fmul_rn(float(src[interleaved ? (size_t)e.source * channels : (size_t)e.source]) * z, e.fraction);
        }
#pragma unroll
        for (int stride = 16; stride; stride >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, stride);
            den += __shfl_down_sync(0xffffffff, den, stride);
        }
        if (lane == 0) {
            int p_loc = p - p_start;
            output[interleaved ? (size_t)(2 * p_loc + dir) * channels + c
                               : (size_t)(dir * channels + c) * band_n + p_loc] =
                projected_value<activate>(div_f32_nr(sum, den + 1.e-7f), slope);
        }
    }
}

// ============================================================================
// Zero-Triton Multi-Timestep Projection Scale Kernel (544x960 -> L1/L2/L3)
// Exact bit-for-bit match to GMFSS / native_geometry.py for arbitrary t or *d_t.
// ============================================================================
template <class T>
__device__ __forceinline__ T scale_round_t(T v, float s);

template <>
__device__ __forceinline__ half scale_round_t<half>(half v, float s) {
    return __hmul(v, __float2half_rn(s));
}
template <>
__device__ __forceinline__ float scale_round_t<float>(float v, float s) {
    return __fmul_rn(v, s);
}

template <class T>
__device__ __forceinline__ T float_to_t(float v);

template <>
__device__ __forceinline__ half float_to_t<half>(float v) { return __float2half_rn(v); }
template <>
__device__ __forceinline__ float float_to_t<float>(float v) { return v; }

template <class T>
__device__ __forceinline__ void load4_vec_t(const T* ptr, T (&dst)[4]);

template <>
__device__ __forceinline__ void load4_vec_t<half>(const half* ptr, half (&dst)[4]) {
    uint2 v = *reinterpret_cast<const uint2*>(ptr);
    *reinterpret_cast<uint2*>(dst) = v;
}
template <>
__device__ __forceinline__ void load4_vec_t<float>(const float* ptr, float (&dst)[4]) {
    float4 v = *reinterpret_cast<const float4*>(ptr);
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}

template <class T>
__device__ __forceinline__ void store4_vec_t(T* ptr, const T (&src)[4]);

template <>
__device__ __forceinline__ void store4_vec_t<half>(half* ptr, const half (&src)[4]) {
    *reinterpret_cast<uint2*>(ptr) = *reinterpret_cast<const uint2*>(src);
}
template <>
__device__ __forceinline__ void store4_vec_t<float>(float* ptr, const float (&src)[4]) {
    *reinterpret_cast<float4*>(ptr) = make_float4(src[0], src[1], src[2], src[3]);
}

template <class T>
__device__ __forceinline__ void store2_vec_t(T* ptr, T a, T b);

template <>
__device__ __forceinline__ void store2_vec_t<half>(half* ptr, half a, half b) {
    __half2 h = __halves2half2(a, b);
    *reinterpret_cast<uint32_t*>(ptr) = *reinterpret_cast<const uint32_t*>(&h);
}
template <>
__device__ __forceinline__ void store2_vec_t<float>(float* ptr, float a, float b) {
    *reinterpret_cast<float2*>(ptr) = make_float2(a, b);
}

template <class T, bool ALIGNED>
__device__ __forceinline__ void load4_t(const T* ptr, T (&dst)[4]) {
    if constexpr (ALIGNED) {
        load4_vec_t<T>(ptr, dst);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = ptr[i];
    }
}

template <class T, bool ALIGNED>
__device__ __forceinline__ void store4_t(T* ptr, const T (&src)[4]) {
    if constexpr (ALIGNED) {
        store4_vec_t<T>(ptr, src);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) ptr[i] = src[i];
    }
}

template <class T, bool ALIGNED>
__device__ __forceinline__ void store2_t(T* ptr, T a, T b) {
    if constexpr (ALIGNED) {
        store2_vec_t<T>(ptr, a, b);
    } else {
        ptr[0] = a;
        ptr[1] = b;
    }
}

template <class DstT, class SrcT>
__device__ __forceinline__ DstT cast_t(SrcT v) {
    return static_cast<DstT>(v);
}

template <>
__device__ __forceinline__ float cast_t<float, half>(half v) {
    return __half2float(v);
}

template <class SrcT, class DstT, bool IS_FLOW, bool ALIGNED>
__device__ __forceinline__ void run_scales_plane(
    const SrcT* __restrict__ src,
    DstT* __restrict__ dst_l1,
    DstT* __restrict__ dst_l2,
    DstT* __restrict__ dst_l3,
    int x3, int y3, int W1, int W2, int W3, float w_t) {
    const int y1_base = y3 << 2;
    const int x1_base = x3 << 2;

    DstT s1[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        SrcT row_in[4];
        size_t off1 = static_cast<size_t>(y1_base + r) * W1 + x1_base;
        load4_t<SrcT, ALIGNED>(src + off1, row_in);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            s1[r][c] = scale_round_t<DstT>(cast_t<DstT, SrcT>(row_in[c]), w_t);
        }
        store4_t<DstT, ALIGNED>(dst_l1 + off1, s1[r]);
    }

    const int y2_base = y3 << 1;
    const int x2_base = x3 << 1;
#pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
        DstT out2[2];
#pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            float avg = 0.25f * (float(s1[2 * dy][2 * dx]) + float(s1[2 * dy][2 * dx + 1]) +
                                 float(s1[2 * dy + 1][2 * dx]) + float(s1[2 * dy + 1][2 * dx + 1]));
            DstT interp = float_to_t<DstT>(avg);
            out2[dx] = IS_FLOW ? scale_round_t<DstT>(interp, 0.5f) : interp;
        }
        store2_t<DstT, ALIGNED>(dst_l2 + static_cast<size_t>(y2_base + dy) * W2 + x2_base, out2[0], out2[1]);
    }

    float avg3 = 0.25f * (float(s1[1][1]) + float(s1[1][2]) + float(s1[2][1]) + float(s1[2][2]));
    DstT interp3 = float_to_t<DstT>(avg3);
    dst_l3[static_cast<size_t>(y3) * W3 + x3] = IS_FLOW ? scale_round_t<DstT>(interp3, 0.25f) : interp3;
}

template <class FlowInT, class FlowOutT, class MetricT, bool ALIGNED>
__global__ void __launch_bounds__(256, 4)
projection_scales_t_kernel(
    const FlowInT* __restrict__ flow,
    const MetricT* __restrict__ metric0,
    const MetricT* __restrict__ metric1,
    FlowOutT* __restrict__ flow_l1,
    FlowOutT* __restrict__ flow_l2,
    FlowOutT* __restrict__ flow_l3,
    MetricT* __restrict__ metric_l1,
    MetricT* __restrict__ metric_l2,
    MetricT* __restrict__ metric_l3,
    float t_scalar,
    float one_minus_t_scalar,
    const float* __restrict__ d_t,
    int H1,
    int W1) {
    const int H2 = H1 >> 1, W2 = W1 >> 1;
    const int H3 = H1 >> 2, W3 = W1 >> 2;
    const int x3 = blockIdx.x * 16 + threadIdx.x;
    const int y3 = blockIdx.y * 16 + threadIdx.y;
    if (x3 >= W3 || y3 >= H3)
        return;
    const int plane = blockIdx.z; // 0..3 flow, 4..5 metric
    const float t = (d_t != nullptr) ? *d_t : t_scalar;
    const float om_t = (d_t != nullptr) ? (1.0f - t) : one_minus_t_scalar;
    const size_t N1 = static_cast<size_t>(H1) * static_cast<size_t>(W1);
    const size_t N2 = static_cast<size_t>(H2) * static_cast<size_t>(W2);
    const size_t N3 = static_cast<size_t>(H3) * static_cast<size_t>(W3);

    if (plane < 4) {
        const float w_t = (plane < 2) ? t : om_t;
        run_scales_plane<FlowInT, FlowOutT, true, ALIGNED>(
            flow + plane * N1, flow_l1 + plane * N1, flow_l2 + plane * N2, flow_l3 + plane * N3,
            x3, y3, W1, W2, W3, w_t);
    } else {
        const int mp = plane - 4;
        const float w_t = (mp == 0) ? t : om_t;
        const MetricT* msrc = (mp == 0) ? metric0 : metric1;
        run_scales_plane<MetricT, MetricT, false, ALIGNED>(
            msrc, metric_l1 + mp * N1, metric_l2 + mp * N2, metric_l3 + mp * N3,
            x3, y3, W1, W2, W3, w_t);
    }
}

template <bool ALIGNED>
static void launch_projection_scales_typed(
    dim3 grid, dim3 block,
    const void* flow, const void* metric0, const void* metric1,
    void* flow_l1, void* flow_l2, void* flow_l3,
    void* metric_l1, void* metric_l2, void* metric_l3,
    float t_scalar, float one_minus_t_scalar, const float* d_t,
    int h1, int w1, int fp32_flow, int fp32_metric, cudaStream_t stream) {
    if (fp32_flow == 1) {
        if (fp32_metric) {
            projection_scales_t_kernel<float, float, float, ALIGNED><<<grid, block, 0, stream>>>(
                (const float*)flow, (const float*)metric0, (const float*)metric1,
                (float*)flow_l1, (float*)flow_l2, (float*)flow_l3,
                (float*)metric_l1, (float*)metric_l2, (float*)metric_l3,
                t_scalar, one_minus_t_scalar, d_t, h1, w1);
        } else {
            projection_scales_t_kernel<float, float, half, ALIGNED><<<grid, block, 0, stream>>>(
                (const float*)flow, (const half*)metric0, (const half*)metric1,
                (float*)flow_l1, (float*)flow_l2, (float*)flow_l3,
                (half*)metric_l1, (half*)metric_l2, (half*)metric_l3,
                t_scalar, one_minus_t_scalar, d_t, h1, w1);
        }
    } else if (fp32_flow == 2) {
        if (fp32_metric) {
            projection_scales_t_kernel<half, float, float, ALIGNED><<<grid, block, 0, stream>>>(
                (const half*)flow, (const float*)metric0, (const float*)metric1,
                (float*)flow_l1, (float*)flow_l2, (float*)flow_l3,
                (float*)metric_l1, (float*)metric_l2, (float*)metric_l3,
                t_scalar, one_minus_t_scalar, d_t, h1, w1);
        } else {
            projection_scales_t_kernel<half, float, half, ALIGNED><<<grid, block, 0, stream>>>(
                (const half*)flow, (const half*)metric0, (const half*)metric1,
                (float*)flow_l1, (float*)flow_l2, (float*)flow_l3,
                (half*)metric_l1, (half*)metric_l2, (half*)metric_l3,
                t_scalar, one_minus_t_scalar, d_t, h1, w1);
        }
    } else {
        if (fp32_metric) {
            projection_scales_t_kernel<half, half, float, ALIGNED><<<grid, block, 0, stream>>>(
                (const half*)flow, (const float*)metric0, (const float*)metric1,
                (half*)flow_l1, (half*)flow_l2, (half*)flow_l3,
                (float*)metric_l1, (float*)metric_l2, (float*)metric_l3,
                t_scalar, one_minus_t_scalar, d_t, h1, w1);
        } else {
            projection_scales_t_kernel<half, half, half, ALIGNED><<<grid, block, 0, stream>>>(
                (const half*)flow, (const half*)metric0, (const half*)metric1,
                (half*)flow_l1, (half*)flow_l2, (half*)flow_l3,
                (half*)metric_l1, (half*)metric_l2, (half*)metric_l3,
                t_scalar, one_minus_t_scalar, d_t, h1, w1);
        }
    }
}

static int launch_projection_scales_impl(
    const void* flow, const void* metric0, const void* metric1,
    void* flow_l1, void* flow_l2, void* flow_l3,
    void* metric_l1, void* metric_l2, void* metric_l3,
    float t_scalar, float one_minus_t_scalar, const float* d_t,
    int h1, int w1,
    int fp32_flow, int fp32_metric, cudaStream_t stream) {
    if (!flow || !metric0 || !metric1 || !flow_l1 || !flow_l2 || !flow_l3 ||
        !metric_l1 || !metric_l2 || !metric_l3)
        return cudaErrorInvalidValue;
    if (h1 <= 0 || w1 <= 0 || (h1 & 3) != 0 || (w1 & 3) != 0)
        return cudaErrorInvalidValue;
    if (d_t != nullptr && (reinterpret_cast<uintptr_t>(d_t) & 3u) != 0u)
        return cudaErrorInvalidValue;

    const size_t fin_elem  = (fp32_flow == 1) ? 4u : 2u;
    const size_t fout_elem = (fp32_flow == 1 || fp32_flow == 2) ? 4u : 2u;
    const size_t met_elem  = fp32_metric ? 4u : 2u;
    auto is_aln = [](const void* p, size_t a) -> bool {
        return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u;
    };
    if (!is_aln(flow, fin_elem) ||
        !is_aln(flow_l1, fout_elem) || !is_aln(flow_l2, fout_elem) || !is_aln(flow_l3, fout_elem) ||
        !is_aln(metric0, met_elem) || !is_aln(metric1, met_elem) ||
        !is_aln(metric_l1, met_elem) || !is_aln(metric_l2, met_elem) || !is_aln(metric_l3, met_elem))
        return cudaErrorInvalidValue;

    const bool vec_aligned =
        is_aln(flow, 4u * fin_elem) &&
        is_aln(flow_l1, 4u * fout_elem) && is_aln(flow_l2, 2u * fout_elem) &&
        is_aln(metric0, 4u * met_elem) && is_aln(metric1, 4u * met_elem) &&
        is_aln(metric_l1, 4u * met_elem) && is_aln(metric_l2, 2u * met_elem);

    // fp32_flow: 0 = FP16 in -> FP16 out, 1 = FP32 in -> FP32 out, 2 = FP16 in -> FP32 out
    const int h3 = h1 >> 2;
    const int w3 = w1 >> 2;
    dim3 grid((w3 + 15) / 16, (h3 + 15) / 16, 6);
    dim3 block(16, 16, 1);
    if (vec_aligned) {
        launch_projection_scales_typed<true>(
            grid, block, flow, metric0, metric1, flow_l1, flow_l2, flow_l3,
            metric_l1, metric_l2, metric_l3, t_scalar, one_minus_t_scalar, d_t,
            h1, w1, fp32_flow, fp32_metric, stream);
    } else {
        launch_projection_scales_typed<false>(
            grid, block, flow, metric0, metric1, flow_l1, flow_l2, flow_l3,
            metric_l1, metric_l2, metric_l3, t_scalar, one_minus_t_scalar, d_t,
            h1, w1, fp32_flow, fp32_metric, stream);
    }
    return cudaGetLastError();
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
    build<fill><<<dim3((w + 31) / 32, (h + 7) / 8, 2), dim3(32, 8), 0, stream>>>(
        (const F*)f0, (const F*)f1, (const M*)m0, (const M*)m1, work, h, w);
}

API size_t workspace_bytes(int n) { return Work(nullptr, n).bytes; }

template <bool activate>
int launch_projection(const half* a, const half* b, const void* f0, const void* f1, const void* m0,
                const void* m1, void* workspace, half* output, int c, int h, int w, int fp32_flow,
                int fp32_metric, float slope, cudaStream_t stream) {
    int n = h * w;
    Work work(workspace, n);
    // Counts, the spill allocator, overflow queue counter, and dense queue length are adjacent.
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

API int projection_scales_t_dt_hw(
    const void* flow, const void* metric0, const void* metric1,
    void* flow_l1, void* flow_l2, void* flow_l3,
    void* metric_l1, void* metric_l2, void* metric_l3,
    float t_scalar, const float* d_t,
    int h1, int w1,
    int fp32_flow, int fp32_metric,
    cudaStream_t stream) {
    return launch_projection_scales_impl(
        flow, metric0, metric1, flow_l1, flow_l2, flow_l3, metric_l1, metric_l2, metric_l3,
        t_scalar, 1.0f - t_scalar, d_t, h1, w1, fp32_flow, fp32_metric, stream);
}

API int projection_scales_t_dt(
    const void* flow, const void* metric0, const void* metric1,
    void* flow_l1, void* flow_l2, void* flow_l3,
    void* metric_l1, void* metric_l2, void* metric_l3,
    float t_scalar, const float* d_t,
    int fp32_flow, int fp32_metric,
    cudaStream_t stream) {
    return launch_projection_scales_impl(
        flow, metric0, metric1, flow_l1, flow_l2, flow_l3, metric_l1, metric_l2, metric_l3,
        t_scalar, 1.0f - t_scalar, d_t, 544, 960, fp32_flow, fp32_metric, stream);
}

API int projection_scales_t(
    const void* flow, const void* metric0, const void* metric1,
    void* flow_l1, void* flow_l2, void* flow_l3,
    void* metric_l1, void* metric_l2, void* metric_l3,
    float t, float one_minus_t,
    int fp32_flow, int fp32_metric,
    cudaStream_t stream) {
    return launch_projection_scales_impl(
        flow, metric0, metric1, flow_l1, flow_l2, flow_l3, metric_l1, metric_l2, metric_l3,
        t, one_minus_t, nullptr, 544, 960, fp32_flow, fp32_metric, stream);
}
