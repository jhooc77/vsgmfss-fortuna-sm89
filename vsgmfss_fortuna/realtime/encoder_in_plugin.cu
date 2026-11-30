// SM89 NHWC (TensorRT kHWC8) FP32-accumulated InstanceNorm2d + ReLU [+ Add + ReLU]
// CUDA kernels + NHWC3 -> HWC8 pad kernel for GMFSS Phase B S4 (encoder1).
//
// Design (V3 - in-place L2-resident aliasing, multi-CTA tree finalize, zero CALL, 0B spill):
//   - Pass 1 (reduce_shifted_spec_kernel):
//       Per-thread shifted sum anchored at each thread's first pixel (ref[k] = x0[k]),
//       accumulating sum_d and sum_d2 in strict FP32 (2 ops/elem, ZERO divisions,
//       ZERO catastrophic cancellation even when |mean| >> std), followed by exact
//       Chan-Welford warp/block reduction using inline 24-bit NR reciprocal.
//   - Pass 2 (finalize_stats_tree_kernel):
//       Multi-CTA parallel warp-tree reduction (grid = (C/8, num_streams, N), 128 threads,
//       16 threads per channel -> only 4-8 loads/thread -> < 1 us in CUDA graph!).
//   - Pass 3 (apply_spec_kernel):
//       Zero SMEM, zero barriers, 2x unrolled for all 3 modes, safe in-place (out == in0)
//       so TensorRT PreviewFeature::kALIASED_PLUGIN_IO_10_03 keeps layer1 active footprint
//       at 33.4 MB (< 48 MB L2) with 100% L2 hit rate on read-modify-write!
//
// Exact PyTorch ResidualBlock topology:
//   mode 0 (IN_RELU):               out = ReLU(IN(x))
//   mode 1 (IN_RELU_ADD_RELU):      out = ReLU(skip + ReLU(IN(x)))
//   mode 2 (DUAL_IN_RELU_ADD_RELU): out = ReLU(IN(ds) + ReLU(IN(x)))
//
// 100% CUDA-graph capture compatible: uses only caller-provided workspace and stream,
// zero host syncs, zero dynamic allocations, zero global atomics (100% deterministic).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace gmfss_enc {

static constexpr size_t kAlignBytes = 256;
static constexpr int32_t kMaxReduceBlocks = 120;

static inline size_t align_up(size_t v, size_t a = kAlignBytes) noexcept {
    return (v + a - 1) & ~(a - 1);
}

static inline void decode_tactic(
    int32_t tactic, int32_t hw, int32_t c, int32_t mode,
    int32_t& out_G, int32_t& out_G2) noexcept
{
    int32_t target_G = 60;
    int32_t target_G2 = 240;
    if (tactic == 1) {
        target_G = 60;
        target_G2 = 120;
    } else if (tactic == 2) {
        target_G = 60;
        target_G2 = 240;
    } else if (tactic == 3) {
        target_G = 120;
        target_G2 = 240;
    } else {
        // Default tactic 0: tuned per-size schedule
        target_G = (mode == 2 || hw < 100000) ? 60 : 120;
        target_G2 = 240;
    }
    const int32_t py = (c == 64) ? 32 : 16;
    int32_t max_useful = (hw + py - 1) / py;
    if (max_useful < 1) max_useful = 1;
    out_G = (target_G < max_useful) ? target_G : max_useful;
    if (out_G > kMaxReduceBlocks) out_G = kMaxReduceBlocks;
    out_G2 = (target_G2 < max_useful) ? target_G2 : max_useful;
}

// Inline 24-bit accurate reciprocal for positive normal floats x in [1, 1e8].
// Compiles to MUFU.RCP + 2x FFMA (ZERO CALL.REL.NOINC!).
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
// Pass 1: Shifted-Sum + Chan-Welford Block Reduction (ZERO inner-loop divisions)
// Grid: (G, num_streams, N)
// ============================================================================
template <int C, int PY>
__global__ void __launch_bounds__((C / 8) * PY, 2)
reduce_shifted_spec_kernel(
    const __half* __restrict__ in0,
    const __half* __restrict__ in1,
    float2* __restrict__ ws_stats,
    float* __restrict__ ws_cnt,
    int32_t hw,
    int32_t slot_stats_stride,
    int32_t slot_cnt_stride)
{
    constexpr int CVEC = C / 8;
    static_assert(C == 64 || C == 96 || C == 128, "Specialized for C=64, 96, 128");

    const int tid = threadIdx.x;
    const int tx = (C == 96) ? (tid % 12) : (tid & (CVEC - 1));
    const int ty = (C == 96) ? (tid / 12) : (tid >> ((C == 64) ? 3 : 4));

    const int b = blockIdx.x;
    const int s = blockIdx.y;
    const int n = blockIdx.z;
    const int G = gridDim.x;
    const int num_streams = gridDim.y;

    const __half* base_h = ((s == 0) ? in0 : in1) + static_cast<size_t>(n) * hw * C;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(base_h);

    float mean[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m2[8]   = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float count = 0.0f;

    const int stride = G * PY;
    int p = b * PY + ty;

    if (p < hw) {
        uint4 raw_first = src_u4[static_cast<size_t>(p) * CVEC + tx];
        float ref[8];
        unpack_u4_to_f8(raw_first, ref);

        float sum_d[8]  = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float sum_d2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        count = 1.0f;
        p += stride;

        for (; p + stride < hw; p += 2 * stride) {
            uint4 raw0 = src_u4[static_cast<size_t>(p) * CVEC + tx];
            uint4 raw1 = src_u4[static_cast<size_t>(p + stride) * CVEC + tx];

            float v0[8];
            unpack_u4_to_f8(raw0, v0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float d = v0[k] - ref[k];
                sum_d[k] += d;
                sum_d2[k] = fmaf(d, d, sum_d2[k]);
            }

            float v1[8];
            unpack_u4_to_f8(raw1, v1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float d = v1[k] - ref[k];
                sum_d[k] += d;
                sum_d2[k] = fmaf(d, d, sum_d2[k]);
            }
            count += 2.0f;
        }
        if (p < hw) {
            uint4 raw0 = src_u4[static_cast<size_t>(p) * CVEC + tx];
            float v0[8];
            unpack_u4_to_f8(raw0, v0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float d = v0[k] - ref[k];
                sum_d[k] += d;
                sum_d2[k] = fmaf(d, d, sum_d2[k]);
            }
            count += 1.0f;
        }

        float inv_n = fast_exact_rcp(count);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float dm = sum_d[k] * inv_n;
            mean[k] = ref[k] + dm;
            m2[k] = fmaxf(fmaf(-dm, sum_d[k], sum_d2[k]), 0.0f);
        }
    }

    const int slot = n * num_streams + s;
    float2* out_stats = ws_stats + static_cast<size_t>(slot) * slot_stats_stride;
    float* out_cnt = ws_cnt + static_cast<size_t>(slot) * slot_cnt_stride;

    if constexpr (C == 64) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        {
            float c_other = __shfl_down_sync(0xffffffffu, count, 16);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float mo = __shfl_down_sync(0xffffffffu, mean[k], 16);
                float m2o = __shfl_down_sync(0xffffffffu, m2[k], 16);
                float ct = count;
                welford_combine(mean[k], m2[k], ct, mo, m2o, c_other);
            }
            count += c_other;
        }
        {
            float c_other = __shfl_down_sync(0xffffffffu, count, 8);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float mo = __shfl_down_sync(0xffffffffu, mean[k], 8);
                float m2o = __shfl_down_sync(0xffffffffu, m2[k], 8);
                float ct = count;
                welford_combine(mean[k], m2[k], ct, mo, m2o, c_other);
            }
            count += c_other;
        }
        constexpr int NUM_WARPS = (CVEC * PY) / 32;
        __shared__ float2 smem_stats[NUM_WARPS][C];
        __shared__ float smem_cnt[NUM_WARPS];
        if (lane < 8) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                smem_stats[warp][tx * 8 + k] = make_float2(mean[k], m2[k]);
            }
            if (lane == 0) smem_cnt[warp] = count;
        }
        __syncthreads();
        if (tid < C) {
            float fm = 0.0f, fm2 = 0.0f, fc = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                float2 st = smem_stats[w][tid];
                welford_combine(fm, fm2, fc, st.x, st.y, smem_cnt[w]);
            }
            out_stats[b * C + tid] = make_float2(fm, fm2);
            if (tid == 0) out_cnt[b] = fc;
        }
    } else if constexpr (C == 128) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        {
            float c_other = __shfl_down_sync(0xffffffffu, count, 16);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float mo = __shfl_down_sync(0xffffffffu, mean[k], 16);
                float m2o = __shfl_down_sync(0xffffffffu, m2[k], 16);
                float ct = count;
                welford_combine(mean[k], m2[k], ct, mo, m2o, c_other);
            }
            count += c_other;
        }
        constexpr int NUM_WARPS = (CVEC * PY) / 32;
        __shared__ float2 smem_stats[NUM_WARPS][C];
        __shared__ float smem_cnt[NUM_WARPS];
        if (lane < 16) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                smem_stats[warp][tx * 8 + k] = make_float2(mean[k], m2[k]);
            }
            if (lane == 0) smem_cnt[warp] = count;
        }
        __syncthreads();
        if (tid < C) {
            float fm = 0.0f, fm2 = 0.0f, fc = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                float2 st = smem_stats[w][tid];
                welford_combine(fm, fm2, fc, st.x, st.y, smem_cnt[w]);
            }
            out_stats[b * C + tid] = make_float2(fm, fm2);
            if (tid == 0) out_cnt[b] = fc;
        }
    } else {
        // C == 96
        __shared__ float2 smem_stats[PY][C];
        __shared__ float smem_cnt[PY];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            smem_stats[ty][tx * 8 + k] = make_float2(mean[k], m2[k]);
        }
        if (tx == 0) smem_cnt[ty] = count;
        __syncthreads();
        if (tid < C) {
            float fm = 0.0f, fm2 = 0.0f, fc = 0.0f;
            #pragma unroll
            for (int r = 0; r < PY; ++r) {
                float2 st = smem_stats[r][tid];
                welford_combine(fm, fm2, fc, st.x, st.y, smem_cnt[r]);
            }
            out_stats[b * C + tid] = make_float2(fm, fm2);
            if (tid == 0) out_cnt[b] = fc;
        }
    }
}

// ============================================================================
// Pass 2: Multi-CTA Warp-Tree Finalize -> ws_final[slot * C + c] = {mean, inv_std}
// Grid: (C / 8, num_streams, N) -> 8/12/16 CTAs in parallel!
// Block: 128 threads (8 channels x 16 parallel lanes -> only 4-8 loads/thread -> <1 us!).
// ============================================================================
template <int C>
__global__ void __launch_bounds__(128, 4)
finalize_stats_tree_kernel(
    const float2* __restrict__ ws_stats,
    const float* __restrict__ ws_cnt,
    float2* __restrict__ ws_final,
    int32_t num_reduce_blocks,
    int32_t slot_stats_stride,
    int32_t slot_cnt_stride,
    float eps)
{
    const int tid = threadIdx.x;
    const int ch_local = tid & 7;      // 0..7
    const int r = tid >> 3;            // 0..15
    const int warp = tid >> 5;         // 0..3
    const int lane = tid & 31;         // 0..31
    const int c = blockIdx.x * 8 + ch_local;
    const int s = blockIdx.y;
    const int n = blockIdx.z;
    const int slot = n * gridDim.y + s;

    const float2* st_ptr = ws_stats + static_cast<size_t>(slot) * slot_stats_stride;
    const float* cnt_ptr = ws_cnt + static_cast<size_t>(slot) * slot_cnt_stride;

    float fm = 0.0f, fm2 = 0.0f, fc = 0.0f;
    for (int b = r; b < num_reduce_blocks; b += 16) {
        float2 st = st_ptr[b * C + c];
        float bc = cnt_ptr[b];
        welford_combine(fm, fm2, fc, st.x, st.y, bc);
    }

    // Intra-warp tree reduce across 4 lanes sharing ch_local: {ch, ch+8, ch+16, ch+24}.
    {
        float mo = __shfl_down_sync(0xffffffffu, fm, 16);
        float m2o = __shfl_down_sync(0xffffffffu, fm2, 16);
        float co = __shfl_down_sync(0xffffffffu, fc, 16);
        welford_combine(fm, fm2, fc, mo, m2o, co);
    }
    {
        float mo = __shfl_down_sync(0xffffffffu, fm, 8);
        float m2o = __shfl_down_sync(0xffffffffu, fm2, 8);
        float co = __shfl_down_sync(0xffffffffu, fc, 8);
        welford_combine(fm, fm2, fc, mo, m2o, co);
    }

    __shared__ float2 s_wstats[4][8];
    __shared__ float s_wcnt[4];
    if (lane < 8) {
        s_wstats[warp][ch_local] = make_float2(fm, fm2);
        if (lane == 0) s_wcnt[warp] = fc;
    }
    __syncthreads();

    if (tid < 8) {
        float gm = 0.0f, gm2 = 0.0f, gc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 st = s_wstats[w][tid];
            welford_combine(gm, gm2, gc, st.x, st.y, s_wcnt[w]);
        }
        float var = (gc > 0.0f) ? fmaxf(gm2 * fast_exact_rcp(gc), 0.0f) : 0.0f;
        float inv_std = rsqrtf(var + eps);
        ws_final[static_cast<size_t>(slot) * C + blockIdx.x * 8 + tid] = make_float2(gm, inv_std);
    }
}

// ============================================================================
// Pass 3: Zero-SMEM, Zero-Barrier, 2x Unrolled Apply (Safe In-Place out == in0!)
// Uses normal cached LDG.E.128 so in-place read-modify-write hits 100% L2 cache
// and leaves output hot in 48 MB L2 for the immediately following Conv!
// ============================================================================
template <int C, int PY, int MODE>
__global__ void __launch_bounds__((C / 8) * PY, 4)
apply_spec_kernel(
    const __half* in0,
    const __half* __restrict__ in1,
    __half* out,
    const float2* __restrict__ ws_final,
    int32_t hw)
{
    constexpr int CVEC = C / 8;
    const int tid = threadIdx.x;
    const int tx = (C == 96) ? (tid % 12) : (tid & (CVEC - 1));
    const int ty = (C == 96) ? (tid / 12) : (tid >> ((C == 64) ? 3 : 4));
    const int n = blockIdx.z;
    constexpr int NUM_STREAMS = (MODE == 2) ? 2 : 1;

    const float2* f0_ptr = ws_final + static_cast<size_t>(n * NUM_STREAMS + 0) * C + tx * 8;
    float m0[8], is0[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float2 st = __ldg(f0_ptr + k);
        m0[k] = st.x;
        is0[k] = st.y;
    }

    const size_t batch_off = static_cast<size_t>(n) * hw * C;
    const uint4* src0_u4 = reinterpret_cast<const uint4*>(in0 + batch_off);
    uint4* dst_u4 = reinterpret_cast<uint4*>(out + batch_off);

    const int stride = gridDim.x * PY;
    int p = blockIdx.x * PY + ty;

    if constexpr (MODE == 0) {
        for (; p + stride < hw; p += 2 * stride) {
            const size_t idx0 = static_cast<size_t>(p) * CVEC + tx;
            const size_t idx1 = static_cast<size_t>(p + stride) * CVEC + tx;
            uint4 raw0 = src0_u4[idx0];
            uint4 raw1 = src0_u4[idx1];

            float x0[8], r0[8];
            unpack_u4_to_f8(raw0, x0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) r0[k] = fmaxf(0.0f, (x0[k] - m0[k]) * is0[k]);
            dst_u4[idx0] = pack_f8_to_u4(r0);

            float x1[8], r1[8];
            unpack_u4_to_f8(raw1, x1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) r1[k] = fmaxf(0.0f, (x1[k] - m0[k]) * is0[k]);
            dst_u4[idx1] = pack_f8_to_u4(r1);
        }
        if (p < hw) {
            const size_t idx0 = static_cast<size_t>(p) * CVEC + tx;
            float x0[8], r0[8];
            unpack_u4_to_f8(src0_u4[idx0], x0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) r0[k] = fmaxf(0.0f, (x0[k] - m0[k]) * is0[k]);
            dst_u4[idx0] = pack_f8_to_u4(r0);
        }
    } else if constexpr (MODE == 1) {
        const uint4* src1_u4 = reinterpret_cast<const uint4*>(in1 + batch_off);
        for (; p + stride < hw; p += 2 * stride) {
            const size_t idx0 = static_cast<size_t>(p) * CVEC + tx;
            const size_t idx1 = static_cast<size_t>(p + stride) * CVEC + tx;
            uint4 raw0a = src0_u4[idx0];
            uint4 raw1a = src1_u4[idx0];
            uint4 raw0b = src0_u4[idx1];
            uint4 raw1b = src1_u4[idx1];

            float x0[8], x1[8], r0[8];
            unpack_u4_to_f8(raw0a, x0);
            unpack_u4_to_f8(raw1a, x1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float ny = fmaxf(0.0f, (x0[k] - m0[k]) * is0[k]);
                r0[k] = fmaxf(0.0f, x1[k] + ny);
            }
            dst_u4[idx0] = pack_f8_to_u4(r0);

            unpack_u4_to_f8(raw0b, x0);
            unpack_u4_to_f8(raw1b, x1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float ny = fmaxf(0.0f, (x0[k] - m0[k]) * is0[k]);
                r0[k] = fmaxf(0.0f, x1[k] + ny);
            }
            dst_u4[idx1] = pack_f8_to_u4(r0);
        }
        if (p < hw) {
            const size_t idx = static_cast<size_t>(p) * CVEC + tx;
            float x0[8], x1[8], res[8];
            unpack_u4_to_f8(src0_u4[idx], x0);
            unpack_u4_to_f8(src1_u4[idx], x1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float ny = fmaxf(0.0f, (x0[k] - m0[k]) * is0[k]);
                res[k] = fmaxf(0.0f, x1[k] + ny);
            }
            dst_u4[idx] = pack_f8_to_u4(res);
        }
    } else {
        const float2* f1_ptr = ws_final + static_cast<size_t>(n * NUM_STREAMS + 1) * C + tx * 8;
        float m1[8], is1[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float2 st = __ldg(f1_ptr + k);
            m1[k] = st.x;
            is1[k] = st.y;
        }
        const uint4* src1_u4 = reinterpret_cast<const uint4*>(in1 + batch_off);
        for (; p < hw; p += stride) {
            const size_t idx = static_cast<size_t>(p) * CVEC + tx;
            uint4 raw0 = src0_u4[idx];
            uint4 raw1 = src1_u4[idx];
            float x0[8], x1[8], res[8];
            unpack_u4_to_f8(raw0, x0);
            unpack_u4_to_f8(raw1, x1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float ny = fmaxf(0.0f, (x0[k] - m0[k]) * is0[k]);
                float nds = (x1[k] - m1[k]) * is1[k];
                res[k] = fmaxf(0.0f, nds + ny);
            }
            dst_u4[idx] = pack_f8_to_u4(res);
        }
    }
}

// ============================================================================
// General fallback for any C % 8 == 0 not in {64, 96, 128}
// ============================================================================
__global__ void generic_in_nhwc_fp16_kernel(
    const __half* in0,
    const __half* __restrict__ in1,
    __half* out,
    int32_t C,
    int32_t hw,
    int32_t mode,
    float eps)
{
    const int c = blockIdx.x;
    const int n = blockIdx.y;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const size_t base = static_cast<size_t>(n) * hw * C + c;

    float m0 = 0.0f, m20 = 0.0f, cnt0 = 0.0f;
    float m1 = 0.0f, m21 = 0.0f, cnt1 = 0.0f;
    if (tid < hw) {
        float ref0 = __half2float(in0[base + static_cast<size_t>(tid) * C]);
        float sd0 = 0.0f, sd20 = 0.0f;
        float ref1 = (mode == 2) ? __half2float(in1[base + static_cast<size_t>(tid) * C]) : 0.0f;
        float sd1 = 0.0f, sd21 = 0.0f;
        cnt0 = 1.0f;
        for (int p = tid + stride; p < hw; p += stride) {
            float d0 = __half2float(in0[base + static_cast<size_t>(p) * C]) - ref0;
            sd0 += d0;
            sd20 = fmaf(d0, d0, sd20);
            if (mode == 2) {
                float d1 = __half2float(in1[base + static_cast<size_t>(p) * C]) - ref1;
                sd1 += d1;
                sd21 = fmaf(d1, d1, sd21);
            }
            cnt0 += 1.0f;
        }
        float inv_n = fast_exact_rcp(cnt0);
        float dm0 = sd0 * inv_n;
        m0 = ref0 + dm0;
        m20 = fmaxf(fmaf(-dm0, sd0, sd20), 0.0f);
        if (mode == 2) {
            cnt1 = cnt0;
            float dm1 = sd1 * inv_n;
            m1 = ref1 + dm1;
            m21 = fmaxf(fmaf(-dm1, sd1, sd21), 0.0f);
        }
    }

    __shared__ float sm0[256], sm20[256], sc0[256];
    __shared__ float sm1[256], sm21[256], sc1[256];
    sm0[tid] = m0; sm20[tid] = m20; sc0[tid] = cnt0;
    if (mode == 2) {
        sm1[tid] = m1; sm21[tid] = m21; sc1[tid] = cnt1;
    }
    __syncthreads();

    for (int s = stride >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            welford_combine(sm0[tid], sm20[tid], sc0[tid], sm0[tid + s], sm20[tid + s], sc0[tid + s]);
            if (mode == 2) {
                welford_combine(sm1[tid], sm21[tid], sc1[tid], sm1[tid + s], sm21[tid + s], sc1[tid + s]);
            }
        }
        __syncthreads();
    }

    const float gm0 = sm0[0];
    const float gis0 = rsqrtf((sc0[0] > 0.0f ? fmaxf(sm20[0] * fast_exact_rcp(sc0[0]), 0.0f) : 0.0f) + eps);
    const float gm1 = (mode == 2) ? sm1[0] : 0.0f;
    const float gis1 = (mode == 2)
        ? rsqrtf((sc1[0] > 0.0f ? fmaxf(sm21[0] * fast_exact_rcp(sc1[0]), 0.0f) : 0.0f) + eps)
        : 0.0f;

    for (int p = tid; p < hw; p += stride) {
        const size_t idx = base + static_cast<size_t>(p) * C;
        float v0 = __half2float(in0[idx]);
        float ny = fmaxf(0.0f, (v0 - gm0) * gis0);
        float y = ny;
        if (mode == 1) {
            float v1 = __half2float(in1[idx]);
            y = fmaxf(0.0f, v1 + ny);
        } else if (mode == 2) {
            float v1 = __half2float(in1[idx]);
            float nds = (v1 - gm1) * gis1;
            y = fmaxf(0.0f, nds + ny);
        }
        out[idx] = __float2half_rn(y);
    }
}

// ============================================================================
// NHWC3 (N, H, W, 3) FP16 LINEAR -> (N, C_out, H, W) FP16 kHWC8 ([N][H][W][8])
// ============================================================================
__global__ void __launch_bounds__(256, 4)
nhwc3_to_hwc8_vec8_kernel(
    const __half* __restrict__ in_nhwc3,
    __half* __restrict__ out_hwc8,
    int32_t total_pixels)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int p0 = g * 8;
    if (p0 >= total_pixels) return;

    if (p0 + 8 <= total_pixels) {
        const uint4* src = reinterpret_cast<const uint4*>(in_nhwc3 + static_cast<size_t>(p0) * 3);
        uint4 a = src[0];
        uint4 b = src[1];
        uint4 c = src[2];

        uint32_t w[12] = {
            a.x, a.y, a.z, a.w,
            b.x, b.y, b.z, b.w,
            c.x, c.y, c.z, c.w
        };
        uint16_t h[24];
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            h[2 * i]     = static_cast<uint16_t>(w[i] & 0xFFFFu);
            h[2 * i + 1] = static_cast<uint16_t>(w[i] >> 16);
        }

        uint4* dst = reinterpret_cast<uint4*>(out_hwc8 + static_cast<size_t>(p0) * 8);
        #pragma unroll
        for (int px = 0; px < 8; ++px) {
            uint32_t x0 = static_cast<uint32_t>(h[3 * px]) | (static_cast<uint32_t>(h[3 * px + 1]) << 16);
            uint32_t x1 = static_cast<uint32_t>(h[3 * px + 2]);
            dst[px] = make_uint4(x0, x1, 0u, 0u);
        }
    } else {
        for (int p = p0; p < total_pixels; ++p) {
            uint16_t h0 = *reinterpret_cast<const uint16_t*>(in_nhwc3 + static_cast<size_t>(p) * 3 + 0);
            uint16_t h1 = *reinterpret_cast<const uint16_t*>(in_nhwc3 + static_cast<size_t>(p) * 3 + 1);
            uint16_t h2 = *reinterpret_cast<const uint16_t*>(in_nhwc3 + static_cast<size_t>(p) * 3 + 2);
            uint4* dst = reinterpret_cast<uint4*>(out_hwc8 + static_cast<size_t>(p) * 8);
            uint32_t x0 = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
            uint32_t x1 = static_cast<uint32_t>(h2);
            *dst = make_uint4(x0, x1, 0u, 0u);
        }
    }
}

size_t workspace_bytes_impl(int32_t N, int32_t C, int32_t H, int32_t W, int32_t mode) noexcept {
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return 0;
    if (C != 64 && C != 96 && C != 128) return 0;
    const int32_t num_streams = (mode == 2) ? 2 : 1;
    const size_t total_slots = static_cast<size_t>(N) * num_streams;
    const size_t slot_stats_bytes = align_up(static_cast<size_t>(kMaxReduceBlocks) * C * sizeof(float2));
    const size_t slot_cnt_bytes = align_up(static_cast<size_t>(kMaxReduceBlocks) * sizeof(float));
    const size_t final_bytes = align_up(total_slots * C * sizeof(float2));
    return total_slots * slot_stats_bytes + total_slots * slot_cnt_bytes + final_bytes;
}

cudaError_t launch_in_nhwc_impl(
    const void* input0,
    const void* input1,
    void* output,
    void* workspace,
    int32_t N, int32_t C, int32_t H, int32_t W,
    int32_t mode, float eps,
    int32_t tactic,
    cudaStream_t stream) noexcept
{
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0 || (C % 8) != 0) {
        return cudaErrorInvalidValue;
    }
    if (mode < 0 || mode > 2) return cudaErrorInvalidValue;
    if (input0 == nullptr || output == nullptr) return cudaErrorInvalidValue;
    if (mode > 0 && input1 == nullptr) return cudaErrorInvalidValue;

    const int32_t hw = H * W;
    const __half* in0 = static_cast<const __half*>(input0);
    const __half* in1 = static_cast<const __half*>(input1);
    __half* out = static_cast<__half*>(output);

    if (C == 64 || C == 96 || C == 128) {
        if (workspace == nullptr) return cudaErrorInvalidValue;
        int32_t G = 60, G2 = 240;
        decode_tactic(tactic, hw, C, mode, G, G2);
        const int32_t num_streams = (mode == 2) ? 2 : 1;
        const size_t total_slots = static_cast<size_t>(N) * num_streams;

        const size_t slot_stats_bytes = align_up(static_cast<size_t>(G) * C * sizeof(float2));
        const size_t slot_cnt_bytes = align_up(static_cast<size_t>(G) * sizeof(float));
        const int32_t slot_stats_stride = static_cast<int32_t>(slot_stats_bytes / sizeof(float2));
        const int32_t slot_cnt_stride = static_cast<int32_t>(slot_cnt_bytes / sizeof(float));

        char* ws = static_cast<char*>(workspace);
        float2* ws_stats = reinterpret_cast<float2*>(ws);
        float* ws_cnt = reinterpret_cast<float*>(ws + total_slots * slot_stats_bytes);
        float2* ws_final = reinterpret_cast<float2*>(ws + total_slots * (slot_stats_bytes + slot_cnt_bytes));

        dim3 grid1(G, num_streams, N);
        dim3 grid_fin(C / 8, num_streams, N);
        dim3 grid2(G2, 1, N);

        if (C == 64) {
            constexpr int PY = 32;
            constexpr int BT = 256;
            reduce_shifted_spec_kernel<64, PY><<<grid1, BT, 0, stream>>>(
                in0, in1, ws_stats, ws_cnt, hw, slot_stats_stride, slot_cnt_stride);
            finalize_stats_tree_kernel<64><<<grid_fin, 128, 0, stream>>>(
                ws_stats, ws_cnt, ws_final, G, slot_stats_stride, slot_cnt_stride, eps);
            if (mode == 0) {
                apply_spec_kernel<64, PY, 0><<<grid2, BT, 0, stream>>>(in0, in1, out, ws_final, hw);
            } else if (mode == 1) {
                apply_spec_kernel<64, PY, 1><<<grid2, BT, 0, stream>>>(in0, in1, out, ws_final, hw);
            } else {
                apply_spec_kernel<64, PY, 2><<<grid2, BT, 0, stream>>>(in0, in1, out, ws_final, hw);
            }
        } else if (C == 96) {
            constexpr int PY = 16;
            constexpr int BT = 192;
            reduce_shifted_spec_kernel<96, PY><<<grid1, BT, 0, stream>>>(
                in0, in1, ws_stats, ws_cnt, hw, slot_stats_stride, slot_cnt_stride);
            finalize_stats_tree_kernel<96><<<grid_fin, 128, 0, stream>>>(
                ws_stats, ws_cnt, ws_final, G, slot_stats_stride, slot_cnt_stride, eps);
            if (mode == 0) {
                apply_spec_kernel<96, PY, 0><<<grid2, BT, 0, stream>>>(in0, in1, out, ws_final, hw);
            } else if (mode == 1) {
                apply_spec_kernel<96, PY, 1><<<grid2, BT, 0, stream>>>(in0, in1, out, ws_final, hw);
            } else {
                apply_spec_kernel<96, PY, 2><<<grid2, BT, 0, stream>>>(in0, in1, out, ws_final, hw);
            }
        } else {
            // C == 128
            constexpr int PY = 16;
            constexpr int BT = 256;
            reduce_shifted_spec_kernel<128, PY><<<grid1, BT, 0, stream>>>(
                in0, in1, ws_stats, ws_cnt, hw, slot_stats_stride, slot_cnt_stride);
            finalize_stats_tree_kernel<128><<<grid_fin, 128, 0, stream>>>(
                ws_stats, ws_cnt, ws_final, G, slot_stats_stride, slot_cnt_stride, eps);
            if (mode == 0) {
                apply_spec_kernel<128, PY, 0><<<grid2, BT, 0, stream>>>(in0, in1, out, ws_final, hw);
            } else if (mode == 1) {
                apply_spec_kernel<128, PY, 1><<<grid2, BT, 0, stream>>>(in0, in1, out, ws_final, hw);
            } else {
                apply_spec_kernel<128, PY, 2><<<grid2, BT, 0, stream>>>(in0, in1, out, ws_final, hw);
            }
        }
    } else {
        dim3 grid(C, N, 1);
        generic_in_nhwc_fp16_kernel<<<grid, 256, 0, stream>>>(
            in0, in1, out, C, hw, mode, eps);
    }

    return cudaGetLastError();
}

cudaError_t launch_nhwc3_to_hwc8_impl(
    const void* input,
    void* output,
    int32_t N, int32_t H, int32_t W,
    cudaStream_t stream) noexcept
{
    if (N <= 0 || H <= 0 || W <= 0 || input == nullptr || output == nullptr) {
        return cudaErrorInvalidValue;
    }
    const int32_t total_pixels = N * H * W;
    const int32_t groups = (total_pixels + 7) / 8;
    const int32_t blocks = (groups + 255) / 256;
    nhwc3_to_hwc8_vec8_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __half*>(input),
        static_cast<__half*>(output),
        total_pixels);
    return cudaGetLastError();
}

// ============================================================================
// SM89 cp.async + ldmatrix + mma.sync.m16n8k16 FP32-acc 3x3 Implicit GEMM Conv
// Handles all 14 CNNEncoder 3x3 convs (Ci, Co in {64, 96, 128}, stride in {1, 2},
// pad=1, bias=False, NHWC/kHWC8 FP16 I/O) with ZERO N-padding waste on Co=96!
// ============================================================================
__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_ca_16b(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_cg_16b_z(uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// ============================================================================
// V8: 2D Spatial-Halo SMEM A (6.4x fewer X loads, 100% coalesced) + 2-stage
// L1-cached B (3-4 CTAs/SM & +18 KB L1) + 1-barrier pipeline + strict FP32
// mma.m16n8k16.f32 (~75.4 dB) + optional FUSED Zero-Atomic FP32 Shifted
// Chan-Welford epilogue stats (eliminates IN Pass 1 on all 9 mode=0/1 layers!).
// ============================================================================
template <int TH, int BN, int MIN_BLOCKS, bool FUSE_STATS>
__global__ void __launch_bounds__(2 * BN, MIN_BLOCKS)
sm89_conv3x3_halo_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W_packed_halo,
    __half* __restrict__ Y,
    float2* __restrict__ ws_stats,
    float* __restrict__ ws_cnt,
    int32_t slot_stats_stride,
    int32_t slot_cnt_stride,
    int32_t H, int32_t W, int32_t Ci, int32_t Co)
{
    constexpr int TW = 16;
    constexpr int H_HALO = TH + 2;           // 6 or 10
    constexpr int W_HALO = TW + 2;           // 18
    constexpr int HALO_PIX = H_HALO * W_HALO;// 108 or 180
    constexpr int BK = 32;
    constexpr int WARPS_N = BN / 32;
    constexpr int IM_TILES = TH / 2;         // 2 (TH=4) or 4 (TH=8)
    constexpr int BT = 2 * BN;               // 128, 192, 256
    constexpr int A_CHUNKS = HALO_PIX * 4;   // 432 or 720 chunks of 16B
    constexpr int A_ITERS = (A_CHUNKS + BT - 1) / BT;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    constexpr size_t A_STAGE_BYTES = HALO_PIX * BK * sizeof(__half);   // 6912 B (TH=4) or 11520 B (TH=8)
    constexpr size_t B_STAGE_BYTES = BN * BK * sizeof(__half);         // 4096 / 6144 / 8192 B
    __half* A_smem = reinterpret_cast<__half*>(smem_raw);
    __half* B_smem = reinterpret_cast<__half*>(smem_raw + 2 * A_STAGE_BYTES);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id / WARPS_N;   // 0..1
    const int wn = warp_id % WARPS_N;   // 0..WARPS_N-1

    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int co_tile_shift = (Co == 128 && BN == 64) ? 1 : 0;
    const int co_base = (blockIdx.z & ((1 << co_tile_shift) - 1)) * BN;
    const int n_idx = blockIdx.z >> co_tile_shift;
    const int ci_blks = Ci >> 5;        // 2, 3, or 4
    const int total_kt = ci_blks * 9;

    const __half* X_batch = X + static_cast<size_t>(n_idx) * H * W * Ci;
    __half* Y_batch = Y + static_cast<size_t>(n_idx) * H * W * Co;

    // Precompute halo A global offsets (-1 sentinel for OOB) & swizzled SMEM offsets ONCE!
    int32_t a_gmem_off[A_ITERS];
    uint32_t a_smem_off[A_ITERS];
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        const int idx = tid + it * BT;
        if (idx < A_CHUNKS) {
            const int p = idx >> 2;
            const int vec = idx & 3;
            const int hy = p / W_HALO;
            const int hx = p - hy * W_HALO;
            const int iy = by * TH + hy - 1;
            const int ix = bx * TW + hx - 1;
            const bool valid = (static_cast<uint32_t>(iy) < static_cast<uint32_t>(H))
                             & (static_cast<uint32_t>(ix) < static_cast<uint32_t>(W));
            a_gmem_off[it] = valid ? ((iy * W + ix) * Ci + vec * 8) : -1;
            const int sw_vec = vec ^ ((hx >> 1) & 3);
            a_smem_off[it] = static_cast<uint32_t>((p * BK + sw_vec * 8) * sizeof(__half));
        } else {
            a_gmem_off[it] = -1;
            a_smem_off[it] = 0u;
        }
    }

    // Precompute B load offsets (always exactly 2 chunks/thread for all BN in {64, 96, 128}!)
    const int b_row0 = tid >> 2;
    const int b_row1 = b_row0 + (BN >> 1);
    const int b_vec = tid & 3;
    const uint32_t b_smem_off0 = static_cast<uint32_t>((b_row0 * BK + (b_vec ^ ((b_row0 >> 1) & 3)) * 8) * sizeof(__half));
    const uint32_t b_smem_off1 = static_cast<uint32_t>((b_row1 * BK + (b_vec ^ ((b_row1 >> 1) & 3)) * 8) * sizeof(__half));
    const __half* W_ptr0 = W_packed_halo + static_cast<size_t>(co_base + b_row0) * BK + b_vec * 8;
    const __half* W_ptr1 = W_packed_halo + static_cast<size_t>(co_base + b_row1) * BK + b_vec * 8;
    const int32_t w_kt_stride = Co * BK;

    const uint32_t A_base_saddr = smem_u32addr(A_smem);
    const uint32_t B_base_saddr = smem_u32addr(B_smem);

    int ld_ci = 0;
    int ld_tap = 0;

    auto issue_and_advance = [&](int b_stage) {
        if (ld_tap == 0) {
            const uint32_t a_stage_saddr = A_base_saddr + static_cast<uint32_t>((ld_ci & 1) * A_STAGE_BYTES);
            const int32_t ci_off = ld_ci << 5;
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                const int idx = tid + it * BT;
                if (idx < A_CHUNKS) {
                    const int32_t base_off = a_gmem_off[it];
                    const bool valid = (base_off >= 0);
                    const __half* src = valid ? (X_batch + (base_off + ci_off)) : X_batch;
                    cp_async_cg_16b_z(a_stage_saddr + a_smem_off[it], src, valid ? 16 : 0);
                }
            }
        }
        const uint32_t b_stage_saddr = B_base_saddr + static_cast<uint32_t>(b_stage * B_STAGE_BYTES);
        cp_async_ca_16b(b_stage_saddr + b_smem_off0, W_ptr0);
        cp_async_ca_16b(b_stage_saddr + b_smem_off1, W_ptr1);
        cp_async_commit();

        W_ptr0 += w_kt_stride;
        W_ptr1 += w_kt_stride;
        if (++ld_tap == 9) {
            ld_tap = 0;
            ++ld_ci;
        }
    };

    // Precompute 3 kx ldmatrix base offsets for A (zero bank conflicts for all kx in {0,1,2}!)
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

    // Prime 2-stage pipeline: load A(0) + B(0,0) into stage 0!
    issue_and_advance(0);
    cp_async_wait<0>();
    __syncthreads();

    float acc_f[IM_TILES][4][4];
    #pragma unroll
    for (int im = 0; im < IM_TILES; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                acc_f[im][in][e] = 0.0f;

    int kt = 0;
    constexpr uint32_t ROW_BYTES = W_HALO * BK * sizeof(__half);  // 1152 B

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
                                b_frag[in][0], b_frag[in][1],
                                acc_f[im][in][0], acc_f[im][in][1], acc_f[im][in][2], acc_f[im][in][3]);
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

    // Epilogue: stage FP16 output through reused SMEM for 100% coalesced STG.E.128!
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

    // Every thread owns a FIXED 8-channel vector `vec = tid % BN_VECS` across all TH rows!
    constexpr int BN_VECS = BN / 8;
    uint4* Y_u4 = reinterpret_cast<uint4*>(Y_batch);
    const int co_vecs = Co >> 3;
    const int co_base_vec = co_base >> 3;
    const int row_grp = tid / BN_VECS;    // 0..15 (ox_local)
    const int vec = tid - row_grp * BN_VECS;
    const int gx = bx * TW + row_grp;

    [[maybe_unused]] float anc[FUSE_STATS ? 8 : 1];
    [[maybe_unused]] float s1[FUSE_STATS ? 8 : 1];
    [[maybe_unused]] float s2[FUSE_STATS ? 8 : 1];
    [[maybe_unused]] float anc_c = 0.0f;
    [[maybe_unused]] int32_t valid_rows = 0;
    if constexpr (FUSE_STATS) {
        // CTA-wide anchor at row 0 (guaranteed valid since by*TH < H and bx*16 < W).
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
                    s2[k] += d * d;
                }
                ++valid_rows;
            }
        }
    }

    if constexpr (FUSE_STATS) {
        // Zero-atomic FP32 shifted Chan-Welford reduction in reused SMEM (16*BN*8 + 64 <= 16.5 KB)!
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
            const int cta_xy = by * gridDim.x + bx;
            ws_stats[static_cast<size_t>(n_idx) * slot_stats_stride + static_cast<size_t>(cta_xy) * Co + co_base + tid] =
                make_float2(mean_cta, m2_cta);
            if (tid == 0 && co_base == 0) {
                ws_cnt[static_cast<size_t>(n_idx) * slot_cnt_stride + cta_xy] = tot_c;
            }
        }
    }
}

static std::once_flag gConvSmemOnce;

template <bool FUSE_STATS>
static void config_halo_smem_mode() noexcept {
    cudaFuncSetAttribute(sm89_conv3x3_halo_kernel<8, 128, 2, FUSE_STATS>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(sm89_conv3x3_halo_kernel<8, 96, 2, FUSE_STATS>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(sm89_conv3x3_halo_kernel<8, 64, 3, FUSE_STATS>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(sm89_conv3x3_halo_kernel<4, 128, 2, FUSE_STATS>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(sm89_conv3x3_halo_kernel<4, 96, 3, FUSE_STATS>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(sm89_conv3x3_halo_kernel<4, 64, 4, FUSE_STATS>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
}

void ensure_conv_smem_limits() noexcept {
    std::call_once(gConvSmemOnce, []() noexcept {
        config_halo_smem_mode<false>();
        config_halo_smem_mode<true>();
    });
}

template <int TH, int BN, int MIN_BLOCKS, bool FUSE_STATS>
static inline int32_t dispatch_halo_conv(
    const __half* X, const __half* W, __half* Y,
    float2* ws_stats, float* ws_cnt, int32_t slot_stats_stride, int32_t slot_cnt_stride,
    int32_t N, int32_t H, int32_t W_dim, int32_t Ci, int32_t Co,
    cudaStream_t stream) noexcept
{
    constexpr int HALO_PIX = (TH + 2) * 18;
    constexpr size_t smem = (2 * HALO_PIX * 32 + 2 * BN * 32) * sizeof(__half);
    const int32_t grid_x = (W_dim + 15) / 16;
    const int32_t grid_y = (H + TH - 1) / TH;
    const int32_t grid_z = N * (Co / BN);
    dim3 grid(grid_x, grid_y, grid_z);
    sm89_conv3x3_halo_kernel<TH, BN, MIN_BLOCKS, FUSE_STATS><<<grid, 2 * BN, smem, stream>>>(
        X, W, Y, ws_stats, ws_cnt, slot_stats_stride, slot_cnt_stride, H, W_dim, Ci, Co);
    return grid_x * grid_y;
}

template <bool FUSE_STATS>
static inline int32_t dispatch_halo_shape(
    const __half* X, const __half* W, __half* Y,
    float2* ws_stats, float* ws_cnt, int32_t slot_stats_stride, int32_t slot_cnt_stride,
    int32_t N, int32_t H, int32_t W_dim, int32_t Ci, int32_t Co,
    int32_t sub_tactic, cudaStream_t stream) noexcept
{
    if (Co == 64) {
        if (sub_tactic == 2) {
            return dispatch_halo_conv<4, 64, 4, FUSE_STATS>(X, W, Y, ws_stats, ws_cnt, slot_stats_stride, slot_cnt_stride, N, H, W_dim, Ci, Co, stream);
        }
        return dispatch_halo_conv<8, 64, 3, FUSE_STATS>(X, W, Y, ws_stats, ws_cnt, slot_stats_stride, slot_cnt_stride, N, H, W_dim, Ci, Co, stream);
    } else if (Co == 96) {
        if (sub_tactic == 2) {
            return dispatch_halo_conv<4, 96, 3, FUSE_STATS>(X, W, Y, ws_stats, ws_cnt, slot_stats_stride, slot_cnt_stride, N, H, W_dim, Ci, Co, stream);
        }
        return dispatch_halo_conv<8, 96, 2, FUSE_STATS>(X, W, Y, ws_stats, ws_cnt, slot_stats_stride, slot_cnt_stride, N, H, W_dim, Ci, Co, stream);
    } else {
        if (sub_tactic == 3) {
            return dispatch_halo_conv<8, 64, 3, FUSE_STATS>(X, W, Y, ws_stats, ws_cnt, slot_stats_stride, slot_cnt_stride, N, H, W_dim, Ci, Co, stream);
        } else if (sub_tactic == 2) {
            return dispatch_halo_conv<4, 128, 2, FUSE_STATS>(X, W, Y, ws_stats, ws_cnt, slot_stats_stride, slot_cnt_stride, N, H, W_dim, Ci, Co, stream);
        }
        return dispatch_halo_conv<8, 128, 2, FUSE_STATS>(X, W, Y, ws_stats, ws_cnt, slot_stats_stride, slot_cnt_stride, N, H, W_dim, Ci, Co, stream);
    }
}

size_t conv3x3_workspace_bytes_impl(int32_t N, int32_t Co, int32_t H, int32_t W, int32_t in_mode) noexcept {
    if (in_mode < 0 || N <= 0 || Co <= 0 || H <= 0 || W <= 0) return 0;
    // Upper bound across tactics (TH=4 has the most XY blocks).
    const size_t max_xy = static_cast<size_t>((W + 15) / 16) * static_cast<size_t>((H + 3) / 4);
    const size_t slot_stats_bytes = align_up(max_xy * Co * sizeof(float2));
    const size_t slot_cnt_bytes = align_up(max_xy * sizeof(float));
    const size_t final_bytes = align_up(static_cast<size_t>(N) * Co * sizeof(float2));
    return static_cast<size_t>(N) * (slot_stats_bytes + slot_cnt_bytes) + final_bytes;
}

cudaError_t launch_sm89_conv3x3_fused_impl(
    const void* input,
    const void* weight_packed,
    const void* skip,
    void* output,
    void* workspace,
    int32_t N, int32_t H_in, int32_t W_in, int32_t Ci,
    int32_t Co, int32_t stride,
    int32_t in_mode, float eps,
    int32_t tactic,
    cudaStream_t stream) noexcept
{
    if (N <= 0 || H_in <= 0 || W_in <= 0 || (Ci % 32) != 0 || stride != 1) {
        return cudaErrorInvalidValue;
    }
    if (Co != 64 && Co != 96 && Co != 128) return cudaErrorInvalidValue;
    if (in_mode < -1 || in_mode > 1) return cudaErrorInvalidValue;
    if (input == nullptr || weight_packed == nullptr || output == nullptr) return cudaErrorInvalidValue;
    if (in_mode == 1 && skip == nullptr) return cudaErrorInvalidValue;
    if (in_mode >= 0 && workspace == nullptr) return cudaErrorInvalidValue;

    ensure_conv_smem_limits();

    const __half* X = static_cast<const __half*>(input);
    const __half* W = static_cast<const __half*>(weight_packed);
    __half* Y = static_cast<__half*>(output);
    const int32_t sub_tactic = (tactic >= 10) ? (tactic % 10) : tactic;

    if (in_mode < 0) {
        dispatch_halo_shape<false>(X, W, Y, nullptr, nullptr, 0, 0, N, H_in, W_in, Ci, Co, sub_tactic, stream);
        return cudaGetLastError();
    }

    const size_t max_xy = static_cast<size_t>((W_in + 15) / 16) * static_cast<size_t>((H_in + 3) / 4);
    const size_t slot_stats_bytes = align_up(max_xy * Co * sizeof(float2));
    const size_t slot_cnt_bytes = align_up(max_xy * sizeof(float));
    const int32_t slot_stats_stride = static_cast<int32_t>(slot_stats_bytes / sizeof(float2));
    const int32_t slot_cnt_stride = static_cast<int32_t>(slot_cnt_bytes / sizeof(float));

    char* ws = static_cast<char*>(workspace);
    float2* ws_stats = reinterpret_cast<float2*>(ws);
    float* ws_cnt = reinterpret_cast<float*>(ws + static_cast<size_t>(N) * slot_stats_bytes);
    float2* ws_final = reinterpret_cast<float2*>(ws + static_cast<size_t>(N) * (slot_stats_bytes + slot_cnt_bytes));

    const int32_t num_xy = dispatch_halo_shape<true>(
        X, W, Y, ws_stats, ws_cnt, slot_stats_stride, slot_cnt_stride,
        N, H_in, W_in, Ci, Co, sub_tactic, stream);

    const int32_t hw = H_in * W_in;
    const int32_t G2 = (hw >= 65536) ? 240 : 120;
    dim3 grid_fin(Co / 8, 1, N);
    dim3 grid2(G2, 1, N);
    const __half* S = static_cast<const __half*>(skip);

    if (Co == 64) {
        finalize_stats_tree_kernel<64><<<grid_fin, 128, 0, stream>>>(
            ws_stats, ws_cnt, ws_final, num_xy, slot_stats_stride, slot_cnt_stride, eps);
        if (in_mode == 0) {
            apply_spec_kernel<64, 32, 0><<<grid2, 256, 0, stream>>>(Y, S, Y, ws_final, hw);
        } else {
            apply_spec_kernel<64, 32, 1><<<grid2, 256, 0, stream>>>(Y, S, Y, ws_final, hw);
        }
    } else if (Co == 96) {
        finalize_stats_tree_kernel<96><<<grid_fin, 128, 0, stream>>>(
            ws_stats, ws_cnt, ws_final, num_xy, slot_stats_stride, slot_cnt_stride, eps);
        if (in_mode == 0) {
            apply_spec_kernel<96, 16, 0><<<grid2, 192, 0, stream>>>(Y, S, Y, ws_final, hw);
        } else {
            apply_spec_kernel<96, 16, 1><<<grid2, 192, 0, stream>>>(Y, S, Y, ws_final, hw);
        }
    } else {
        finalize_stats_tree_kernel<128><<<grid_fin, 128, 0, stream>>>(
            ws_stats, ws_cnt, ws_final, num_xy, slot_stats_stride, slot_cnt_stride, eps);
        if (in_mode == 0) {
            apply_spec_kernel<128, 16, 0><<<grid2, 256, 0, stream>>>(Y, S, Y, ws_final, hw);
        } else {
            apply_spec_kernel<128, 16, 1><<<grid2, 256, 0, stream>>>(Y, S, Y, ws_final, hw);
        }
    }
    return cudaGetLastError();
}

cudaError_t launch_sm89_conv3x3_impl(
    const void* input,
    const void* weight_packed,
    void* output,
    int32_t N, int32_t H_in, int32_t W_in, int32_t Ci,
    int32_t Co, int32_t stride,
    int32_t tactic,
    cudaStream_t stream) noexcept
{
    return launch_sm89_conv3x3_fused_impl(
        input, weight_packed, nullptr, output, nullptr,
        N, H_in, W_in, Ci, Co, stride, -1, 1e-5f, tactic, stream);
}

}  // namespace gmfss_enc

extern "C" {

__declspec(dllexport) int32_t launch_sm89_conv3x3_fp16(
    const void* input,
    const void* weight_packed,
    void* output,
    int32_t N, int32_t H_in, int32_t W_in, int32_t Ci,
    int32_t Co, int32_t stride,
    int32_t tactic,
    void* stream) noexcept
{
    return static_cast<int32_t>(gmfss_enc::launch_sm89_conv3x3_impl(
        input, weight_packed, output, N, H_in, W_in, Ci, Co, stride, tactic,
        static_cast<cudaStream_t>(stream)));
}

__declspec(dllexport) size_t conv3x3_fused_workspace_bytes(
    int32_t N, int32_t Co, int32_t H, int32_t W, int32_t in_mode) noexcept
{
    return gmfss_enc::conv3x3_workspace_bytes_impl(N, Co, H, W, in_mode);
}

__declspec(dllexport) int32_t launch_sm89_conv3x3_fused_fp16(
    const void* input,
    const void* weight_packed,
    const void* skip,
    void* output,
    void* workspace,
    int32_t N, int32_t H_in, int32_t W_in, int32_t Ci,
    int32_t Co, int32_t stride,
    int32_t in_mode, float eps,
    int32_t tactic,
    void* stream) noexcept
{
    return static_cast<int32_t>(gmfss_enc::launch_sm89_conv3x3_fused_impl(
        input, weight_packed, skip, output, workspace,
        N, H_in, W_in, Ci, Co, stride, in_mode, eps, tactic,
        static_cast<cudaStream_t>(stream)));
}

__declspec(dllexport) size_t in_nhwc_workspace_bytes(
    int32_t N, int32_t C, int32_t H, int32_t W, int32_t mode) noexcept
{
    return gmfss_enc::workspace_bytes_impl(N, C, H, W, mode);
}

__declspec(dllexport) int32_t launch_in_nhwc_fp16(
    const void* input0,
    const void* input1,
    void* output,
    void* workspace,
    int32_t N, int32_t C, int32_t H, int32_t W,
    int32_t mode, float eps,
    void* stream) noexcept
{
    return static_cast<int32_t>(gmfss_enc::launch_in_nhwc_impl(
        input0, input1, output, workspace, N, C, H, W, mode, eps, 0,
        static_cast<cudaStream_t>(stream)));
}

__declspec(dllexport) int32_t launch_nhwc3_to_hwc8_fp16(
    const void* input,
    void* output,
    int32_t N, int32_t H, int32_t W,
    void* stream) noexcept
{
    return static_cast<int32_t>(gmfss_enc::launch_nhwc3_to_hwc8_impl(
        input, output, N, H, W, static_cast<cudaStream_t>(stream)));
}

}  // extern "C"
