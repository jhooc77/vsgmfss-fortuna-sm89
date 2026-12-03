// In-register 4-lane bitonic sort on lanes 0..3 by source ascending (0 extra memory traffic!).
__device__ __forceinline__ void sort4_subwarp_edges(
    unsigned mask, int base, int lane, int count, int& my_src, float& my_frac, float& my_z) {
    if (count >= 2 && count <= slots) {
        int key = (lane < count) ? my_src : 0x7fffffff;
        auto bstep = [&](int xor_m, bool asc) {
            int p_lane = (lane < 4) ? (lane ^ xor_m) : lane;
            int o_key = __shfl_sync(mask, key, base + p_lane);
            int o_src = __shfl_sync(mask, my_src, base + p_lane);
            float o_frac = __shfl_sync(mask, my_frac, base + p_lane);
            float o_z = __shfl_sync(mask, my_z, base + p_lane);
            if (lane < 4) {
                bool take_other = (lane < p_lane) ? (asc ? (o_key < key) : (o_key > key))
                                                  : (asc ? (o_key > key) : (o_key < key));
                if (take_other) {
                    key = o_key; my_src = o_src; my_frac = o_frac; my_z = o_z;
                }
            }
        };
        bstep(1, (lane & 2) == 0);
        bstep(2, true);
        bstep(1, true);
    }
}

// Simultaneous dual-dir 4-lane bitonic sort: lanes 0..3 sort dir=0, lanes 4..7 sort dir=1 in parallel!
__device__ __forceinline__ void sort4_dual_subwarp_edges(
    unsigned mask, int base, int lane, int count0, int count1,
    int& my_src, float& my_frac, float& my_z) {
    bool s0 = (count0 >= 2 && count0 <= slots);
    bool s1 = (count1 >= 2 && count1 <= slots);
    if (s0 || s1) {
        int h_dir = lane >> 2;
        int h_lane = lane & 3;
        int cnt = h_dir ? count1 : count0;
        bool need = h_dir ? s1 : s0;
        int key = (h_lane < cnt) ? my_src : 0x7fffffff;
        auto bstep = [&](int xor_m, bool asc) {
            int p_lane = lane ^ xor_m;
            int o_key = __shfl_sync(mask, key, base + p_lane);
            int o_src = __shfl_sync(mask, my_src, base + p_lane);
            float o_frac = __shfl_sync(mask, my_frac, base + p_lane);
            float o_z = __shfl_sync(mask, my_z, base + p_lane);
            if (need) {
                bool take_other = (lane < p_lane) ? (asc ? (o_key < key) : (o_key > key))
                                                  : (asc ? (o_key > key) : (o_key < key));
                if (take_other) {
                    key = o_key; my_src = o_src; my_frac = o_frac; my_z = o_z;
                }
            }
        };
        bstep(1, (h_lane & 2) == 0);
        bstep(2, true);
        bstep(1, true);
    }
}

// Eight neighbouring channels per lane, eight lanes per destination pixel.
// Each 8-lane subwarp loads Range once and prefetches primary/overflow Edge
// metadata + importance in parallel across lanes, then broadcasts via __shfl_sync.
template <bool activate, int CHUNKS = 1>
__global__ void gather_cl_chunks(const half* a, const half* b, Work work, half* output, int n,
                                 int channels, float slope) {
    int p = (blockIdx.x * 128 + threadIdx.x) >> 3;
    if (p >= n)
        return;
    int lane = threadIdx.x & 7;
    int base = threadIdx.x & 24;
    unsigned mask = 0xffu << base;
    int dir = blockIdx.z;
    int c_base = (CHUNKS == 1 ? blockIdx.y * 64 : 0) + (lane << 3);

    int count = 0;
    int overflow = 0;
    if (lane == 0) {
        Range range = work.ranges[dir * n + p];
        count = range.count;
        overflow = range.overflow;
    }
    count = __shfl_sync(mask, count, base);
    overflow = __shfl_sync(mask, overflow, base);

    const half* src = dir ? b : a;
    const float* z_ptr = work.importance + dir * n;

    int my_src = 0;
    float my_frac = 0.f;
    float my_z = 0.f;
    if (lane < slots && lane < count) {
        Edge e = work.primary[(size_t)(dir * slots + lane) * n + p];
        my_src = e.source;
        my_frac = e.fraction;
        my_z = z_ptr[my_src];
    }
    sort4_subwarp_edges(mask, base, lane, count, my_src, my_frac, my_z);

    float sum[CHUNKS][8];
#pragma unroll
    for (int ch = 0; ch < CHUNKS; ++ch) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sum[ch][i] = 0.f;
    }
    float den = 0.f;

#pragma unroll
    for (int i = 0; i < slots; ++i) {
        if (i < count) {
            int esrc = __shfl_sync(mask, my_src, base + i);
            float efrac = __shfl_sync(mask, my_frac, base + i);
            float ez = __shfl_sync(mask, my_z, base + i);
            if (lane == 0)
                den += __fmul_rn(ez, efrac);
            const half* row = src + (size_t)esrc * channels + c_base;
#pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                alignas(16) half val[8];
                *reinterpret_cast<uint4*>(val) =
                    *reinterpret_cast<const uint4*>(row + ch * 64);
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    sum[ch][k] += __fmul_rn(float(val[k]) * ez, efrac);
            }
        }
    }

    for (int start = slots; start < count; start += 8) {
        int idx = start + lane;
        int ex_src = 0;
        float ex_frac = 0.f;
        float ex_z = 0.f;
        if (idx < count) {
            Edge e = work.extra[overflow + idx - slots];
            ex_src = e.source;
            ex_frac = e.fraction;
            ex_z = z_ptr[ex_src];
        }
        int limit = count - start < 8 ? count - start : 8;
        for (int i = 0; i < limit; ++i) {
            int esrc = __shfl_sync(mask, ex_src, base + i);
            float efrac = __shfl_sync(mask, ex_frac, base + i);
            float ez = __shfl_sync(mask, ex_z, base + i);
            if (lane == 0)
                den += __fmul_rn(ez, efrac);
            const half* row = src + (size_t)esrc * channels + c_base;
#pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                alignas(16) half val[8];
                *reinterpret_cast<uint4*>(val) =
                    *reinterpret_cast<const uint4*>(row + ch * 64);
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    sum[ch][k] += __fmul_rn(float(val[k]) * ez, efrac);
            }
        }
    }

    float scale = 0.f;
    if (lane == 0)
        scale = 1.f / (den + 1.e-7f);
    scale = __shfl_sync(mask, scale, base);

    half* dst = output + (size_t)(2 * p + dir) * channels + c_base;
#pragma unroll
    for (int ch = 0; ch < CHUNKS; ++ch) {
        alignas(16) half val[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
            val[k] = projected_value<activate>(sum[ch][k] * scale, slope);
        *reinterpret_cast<uint4*>(dst + ch * 64) = *reinterpret_cast<const uint4*>(val);
    }
}

template <bool activate>
__global__ void gather_cl(const half* a, const half* b, Work work, half* output, int n,
                          int channels, float slope) {
    int p = (blockIdx.x * 128 + threadIdx.x) >> 3;
    if (p >= n)
        return;
    int lane = threadIdx.x & 7;
    int base = threadIdx.x & 24;
    unsigned mask = 0xffu << base;
    int dir = blockIdx.z;
    int c_base = blockIdx.y * 64 + (lane << 3);

    int count = 0;
    int overflow = 0;
    if (lane == 0) {
        Range range = work.ranges[dir * n + p];
        count = range.count;
        overflow = range.overflow;
    }
    count = __shfl_sync(mask, count, base);
    overflow = __shfl_sync(mask, overflow, base);

    const half* src = dir ? b : a;
    const float* z_ptr = work.importance + dir * n;

    int my_src = 0;
    float my_frac = 0.f;
    float my_z = 0.f;
    if (lane < slots && lane < count) {
        Edge e = work.primary[(size_t)(dir * slots + lane) * n + p];
        my_src = e.source;
        my_frac = e.fraction;
        my_z = z_ptr[my_src];
    }
    sort4_subwarp_edges(mask, base, lane, count, my_src, my_frac, my_z);

    float sum[8] = {};
    float den = 0.f;

#pragma unroll
    for (int i = 0; i < slots; ++i) {
        if (i < count) {
            int esrc = __shfl_sync(mask, my_src, base + i);
            float efrac = __shfl_sync(mask, my_frac, base + i);
            float ez = __shfl_sync(mask, my_z, base + i);
            if (lane == 0)
                den += __fmul_rn(ez, efrac);
            alignas(16) half val[8];
            *reinterpret_cast<uint4*>(val) =
                *reinterpret_cast<const uint4*>(src + (size_t)esrc * channels + c_base);
#pragma unroll
            for (int k = 0; k < 8; ++k)
                sum[k] += __fmul_rn(float(val[k]) * ez, efrac);
        }
    }

    for (int start = slots; start < count; start += 8) {
        int idx = start + lane;
        int ex_src = 0;
        float ex_frac = 0.f;
        float ex_z = 0.f;
        if (idx < count) {
            Edge e = work.extra[overflow + idx - slots];
            ex_src = e.source;
            ex_frac = e.fraction;
            ex_z = z_ptr[ex_src];
        }
        int limit = count - start < 8 ? count - start : 8;
        for (int i = 0; i < limit; ++i) {
            int esrc = __shfl_sync(mask, ex_src, base + i);
            float efrac = __shfl_sync(mask, ex_frac, base + i);
            float ez = __shfl_sync(mask, ex_z, base + i);
            if (lane == 0)
                den += __fmul_rn(ez, efrac);
            alignas(16) half val[8];
            *reinterpret_cast<uint4*>(val) =
                *reinterpret_cast<const uint4*>(src + (size_t)esrc * channels + c_base);
#pragma unroll
            for (int k = 0; k < 8; ++k)
                sum[k] += __fmul_rn(float(val[k]) * ez, efrac);
        }
    }

    float scale = 0.f;
    if (lane == 0)
        scale = 1.f / (den + 1.e-7f);
    scale = __shfl_sync(mask, scale, base);

    alignas(16) half val[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
        val[k] = projected_value<activate>(sum[k] * scale, slope);
    *reinterpret_cast<uint4*>(output + (size_t)(2 * p + dir) * channels + c_base) =
        *reinterpret_cast<const uint4*>(val);
}

// Banded destination-pull gather: processes BOTH dir=0 and dir=1 in one subwarp
// with simultaneous 8-lane dual-dir Range/Primary/Importance prefetch + dual-dir sort4!
// Bit-for-bit identical (0.0 diff) to full-frame gather_cl_chunks sliced at [y0:y1].
template <bool activate, int CHUNKS = 1>
__global__ void gather_cl_chunks_band(const half* __restrict__ a, const half* __restrict__ b, Work work,
                                      half* __restrict__ output_band, int n, int p_start, int band_n,
                                      int channels, float slope) {
    int p_loc = (blockIdx.x * 128 + threadIdx.x) >> 3;
    if (p_loc >= band_n)
        return;
    int p = p_start + p_loc;
    int lane = threadIdx.x & 7;
    int base = threadIdx.x & 24;
    unsigned mask = 0xffu << base;
    int c_base = (CHUNKS == 1 ? blockIdx.y * 64 : 0) + (lane << 3);

    int r_cnt = 0, r_ovf = 0;
    if (lane == 0 || lane == 4) {
        int d = lane >> 2;
        Range range = work.ranges[d * n + p];
        r_cnt = range.count;
        r_ovf = range.overflow;
    }
    int count0 = __shfl_sync(mask, r_cnt, base);
    int ovf0   = __shfl_sync(mask, r_ovf, base);
    int count1 = __shfl_sync(mask, r_cnt, base + 4);
    int ovf1   = __shfl_sync(mask, r_ovf, base + 4);

    int h_dir = lane >> 2;
    int h_slot = lane & 3;
    int h_cnt = h_dir ? count1 : count0;
    int my_src = 0;
    float my_frac = 0.f;
    float my_z = 0.f;
    if (h_slot < h_cnt) {
        Edge e = work.primary[(size_t)(h_dir * slots + h_slot) * n + p];
        my_src = e.source;
        my_frac = e.fraction;
        my_z = work.importance[h_dir * n + my_src];
    }
    sort4_dual_subwarp_edges(mask, base, lane, count0, count1, my_src, my_frac, my_z);

#pragma unroll
    for (int dir = 0; dir < 2; ++dir) {
        int count = dir ? count1 : count0;
        int overflow = dir ? ovf1 : ovf0;
        int sh_base = base + (dir << 2);
        const half* src = dir ? b : a;
        const float* z_ptr = work.importance + dir * n;

        float sum[CHUNKS][8];
#pragma unroll
        for (int ch = 0; ch < CHUNKS; ++ch) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                sum[ch][i] = 0.f;
        }
        float den = 0.f;

        // 2-way parallel MLP prefetch for CHUNKS=1..3 (0-LSB bitwise identical!)
        int esrc_p[slots];
        float efrac_p[slots];
        float ez_p[slots];
#pragma unroll
        for (int i = 0; i < slots; ++i) {
            esrc_p[i]  = __shfl_sync(mask, my_src,  sh_base + i);
            efrac_p[i] = __shfl_sync(mask, my_frac, sh_base + i);
            ez_p[i]    = __shfl_sync(mask, my_z,    sh_base + i);
        }
#pragma unroll
        for (int pair = 0; pair < slots; pair += 2) {
            alignas(16) uint4 v0[CHUNKS], v1[CHUNKS];
            if (pair < count) {
                const half* row0 = src + (size_t)esrc_p[pair] * channels + c_base;
#pragma unroll
                for (int ch = 0; ch < CHUNKS; ++ch)
                    v0[ch] = __ldg(reinterpret_cast<const uint4*>(row0 + ch * 64));
            }
            if (pair + 1 < count) {
                const half* row1 = src + (size_t)esrc_p[pair + 1] * channels + c_base;
#pragma unroll
                for (int ch = 0; ch < CHUNKS; ++ch)
                    v1[ch] = __ldg(reinterpret_cast<const uint4*>(row1 + ch * 64));
            }
            if (pair < count) {
                float efrac = efrac_p[pair], ez = ez_p[pair];
                if (lane == 0) den += __fmul_rn(ez, efrac);
#pragma unroll
                for (int ch = 0; ch < CHUNKS; ++ch) {
                    const half* vh = reinterpret_cast<const half*>(&v0[ch]);
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        sum[ch][k] += __fmul_rn(float(vh[k]) * ez, efrac);
                }
            }
            if (pair + 1 < count) {
                float efrac = efrac_p[pair + 1], ez = ez_p[pair + 1];
                if (lane == 0) den += __fmul_rn(ez, efrac);
#pragma unroll
                for (int ch = 0; ch < CHUNKS; ++ch) {
                    const half* vh = reinterpret_cast<const half*>(&v1[ch]);
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        sum[ch][k] += __fmul_rn(float(vh[k]) * ez, efrac);
                }
            }
        }

        for (int start = slots; start < count; start += 8) {
            int idx = start + lane;
            int ex_src = 0;
            float ex_frac = 0.f;
            float ex_z = 0.f;
            if (idx < count) {
                Edge e = work.extra[overflow + idx - slots];
                ex_src = e.source;
                ex_frac = e.fraction;
                ex_z = z_ptr[ex_src];
            }
            int limit = count - start < 8 ? count - start : 8;
            for (int i = 0; i < limit; ++i) {
                int esrc = __shfl_sync(mask, ex_src, base + i);
                float efrac = __shfl_sync(mask, ex_frac, base + i);
                float ez = __shfl_sync(mask, ex_z, base + i);
                if (lane == 0)
                    den += __fmul_rn(ez, efrac);
                const half* row = src + (size_t)esrc * channels + c_base;
#pragma unroll
                for (int ch = 0; ch < CHUNKS; ++ch) {
                    alignas(16) half val[8];
                    *reinterpret_cast<uint4*>(val) =
                        __ldg(reinterpret_cast<const uint4*>(row + ch * 64));
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        sum[ch][k] += __fmul_rn(float(val[k]) * ez, efrac);
                }
            }
        }

        float scale = 0.f;
        if (lane == 0)
            scale = 1.f / (den + 1.e-7f);
        scale = __shfl_sync(mask, scale, base);

        half* dst = output_band + (size_t)(2 * p_loc + dir) * channels + c_base;
#pragma unroll
        for (int ch = 0; ch < CHUNKS; ++ch) {
            alignas(16) half val[8];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                val[k] = projected_value<activate>(sum[ch][k] * scale, slope);
            *reinterpret_cast<uint4*>(dst + ch * 64) = *reinterpret_cast<const uint4*>(val);
        }
    }
}

// Single-pass fused RGB (16ch HWC8) + L1 Feature (64ch -> 128ch HWC8) gather!
// Simultaneous 8-lane dual-dir Range/Primary/Importance prefetch + dual-dir sort4!
// Exact 0-LSB bitwise match to separate gather_rgb_hwc8_band + gather_cl_chunks_band.
template <bool activate>
__global__ void gather_first_fused_hwc8_band(
    const half* __restrict__ rgb0, const half* __restrict__ rgb1,
    const half* __restrict__ f0, const half* __restrict__ f1,
    Work work, half* __restrict__ image_band, half* __restrict__ feat_band,
    int n, int p_start, int band_n, float slope) {
    int p_loc = (blockIdx.x * 128 + threadIdx.x) >> 3;
    if (p_loc >= band_n)
        return;
    int p = p_start + p_loc;
    int lane = threadIdx.x & 7;
    int base = threadIdx.x & 24;
    unsigned mask = 0xffu << base;
    int c_base = lane << 3;

    int r_cnt = 0, r_ovf = 0;
    if (lane == 0 || lane == 4) {
        int d = lane >> 2;
        Range range = work.ranges[d * n + p];
        r_cnt = range.count;
        r_ovf = range.overflow;
    }
    int count0 = __shfl_sync(mask, r_cnt, base);
    int ovf0   = __shfl_sync(mask, r_ovf, base);
    int count1 = __shfl_sync(mask, r_cnt, base + 4);
    int ovf1   = __shfl_sync(mask, r_ovf, base + 4);

    int h_dir = lane >> 2;
    int h_slot = lane & 3;
    int h_cnt = h_dir ? count1 : count0;
    int my_src = 0;
    float my_frac = 0.f;
    float my_z = 0.f;
    if (h_slot < h_cnt) {
        Edge e = work.primary[(size_t)(h_dir * slots + h_slot) * n + p];
        my_src = e.source;
        my_frac = e.fraction;
        my_z = work.importance[h_dir * n + my_src];
    }
    sort4_dual_subwarp_edges(mask, base, lane, count0, count1, my_src, my_frac, my_z);

    half rgb_warp0 = __float2half(0.f);
    half rgb_warp1 = __float2half(0.f);

#pragma unroll
    for (int dir = 0; dir < 2; ++dir) {
        int count = dir ? count1 : count0;
        int overflow = dir ? ovf1 : ovf0;
        int sh_base = base + (dir << 2);
        const half* f_src = dir ? f1 : f0;
        const half* r_src = (dir ? rgb1 : rgb0) + (size_t)lane * n;
        const float* z_ptr = work.importance + dir * n;

        float sum[8] = {};
        float sum_rgb = 0.f;
        float den = 0.f;

        // 2-way parallel MLP prefetch of primary slot feature + RGB vectors (keeps <=64 regs, 0-LSB!)
        int esrc_p[slots];
        float efrac_p[slots];
        float ez_p[slots];
#pragma unroll
        for (int i = 0; i < slots; ++i) {
            esrc_p[i]  = __shfl_sync(mask, my_src,  sh_base + i);
            efrac_p[i] = __shfl_sync(mask, my_frac, sh_base + i);
            ez_p[i]    = __shfl_sync(mask, my_z,    sh_base + i);
        }
#pragma unroll
        for (int pair = 0; pair < slots; pair += 2) {
            alignas(16) uint4 fv0, fv1;
            half rv0 = __float2half(0.f), rv1 = __float2half(0.f);
            if (pair < count) {
                fv0 = __ldg(reinterpret_cast<const uint4*>(f_src + (size_t)esrc_p[pair] * 64 + c_base));
                if (lane < 3) rv0 = __ldg(r_src + esrc_p[pair]);
            }
            if (pair + 1 < count) {
                fv1 = __ldg(reinterpret_cast<const uint4*>(f_src + (size_t)esrc_p[pair + 1] * 64 + c_base));
                if (lane < 3) rv1 = __ldg(r_src + esrc_p[pair + 1]);
            }
            if (pair < count) {
                float efrac = efrac_p[pair], ez = ez_p[pair];
                if (lane == 0) den += __fmul_rn(ez, efrac);
                if (lane < 3) sum_rgb += __fmul_rn(float(rv0) * ez, efrac);
                const half* vh = reinterpret_cast<const half*>(&fv0);
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    sum[k] += __fmul_rn(float(vh[k]) * ez, efrac);
            }
            if (pair + 1 < count) {
                float efrac = efrac_p[pair + 1], ez = ez_p[pair + 1];
                if (lane == 0) den += __fmul_rn(ez, efrac);
                if (lane < 3) sum_rgb += __fmul_rn(float(rv1) * ez, efrac);
                const half* vh = reinterpret_cast<const half*>(&fv1);
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    sum[k] += __fmul_rn(float(vh[k]) * ez, efrac);
            }
        }

        for (int start = slots; start < count; start += 8) {
            int idx = start + lane;
            int ex_src = 0;
            float ex_frac = 0.f;
            float ex_z = 0.f;
            if (idx < count) {
                Edge e = work.extra[overflow + idx - slots];
                ex_src = e.source;
                ex_frac = e.fraction;
                ex_z = z_ptr[ex_src];
            }
            int limit = count - start < 8 ? count - start : 8;
            for (int i = 0; i < limit; ++i) {
                int esrc = __shfl_sync(mask, ex_src, base + i);
                float efrac = __shfl_sync(mask, ex_frac, base + i);
                float ez = __shfl_sync(mask, ex_z, base + i);
                if (lane == 0)
                    den += __fmul_rn(ez, efrac);
                if (lane < 3)
                    sum_rgb += __fmul_rn(float(__ldg(r_src + esrc)) * ez, efrac);
                alignas(16) half val[8];
                *reinterpret_cast<uint4*>(val) =
                    __ldg(reinterpret_cast<const uint4*>(f_src + (size_t)esrc * 64 + c_base));
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    sum[k] += __fmul_rn(float(val[k]) * ez, efrac);
            }
        }

        float scale = 0.f;
        if (lane == 0)
            scale = 1.f / (den + 1.e-7f);
        scale = __shfl_sync(mask, scale, base);

        alignas(16) half val[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
            val[k] = projected_value<activate>(sum[k] * scale, slope);
        *reinterpret_cast<uint4*>(feat_band + (size_t)(2 * p_loc + dir) * 64 + c_base) =
            *reinterpret_cast<const uint4*>(val);

        if (lane < 3) {
            half wv = __float2half_rn(sum_rgb * scale);
            if (dir == 0) rgb_warp0 = wv;
            else rgb_warp1 = wv;
        }
    }

    uint32_t u_ep0 = (lane < 3) ? static_cast<uint32_t>(__half_as_ushort(rgb0[(size_t)lane * n + p])) : 0u;
    uint32_t u_ep1 = (lane < 3) ? static_cast<uint32_t>(__half_as_ushort(rgb1[(size_t)lane * n + p])) : 0u;
    uint32_t u_w0  = static_cast<uint32_t>(__half_as_ushort(rgb_warp0));
    uint32_t u_w1  = static_cast<uint32_t>(__half_as_ushort(rgb_warp1));

    uint32_t e0_0 = __shfl_sync(mask, u_ep0, base + 0);
    uint32_t e0_1 = __shfl_sync(mask, u_ep0, base + 1);
    uint32_t e0_2 = __shfl_sync(mask, u_ep0, base + 2);
    uint32_t w0_0 = __shfl_sync(mask, u_w0,  base + 0);
    uint32_t w0_1 = __shfl_sync(mask, u_w0,  base + 1);
    uint32_t w0_2 = __shfl_sync(mask, u_w0,  base + 2);
    uint32_t w1_0 = __shfl_sync(mask, u_w1,  base + 0);
    uint32_t w1_1 = __shfl_sync(mask, u_w1,  base + 1);
    uint32_t w1_2 = __shfl_sync(mask, u_w1,  base + 2);
    uint32_t e1_0 = __shfl_sync(mask, u_ep1, base + 0);
    uint32_t e1_1 = __shfl_sync(mask, u_ep1, base + 1);
    uint32_t e1_2 = __shfl_sync(mask, u_ep1, base + 2);

    uint32_t out_h2 = 0u;
    if (lane == 0) out_h2 = e0_0 | (e0_1 << 16);
    else if (lane == 1) out_h2 = e0_2 | (w0_0 << 16);
    else if (lane == 2) out_h2 = w0_1 | (w0_2 << 16);
    else if (lane == 3) out_h2 = w1_0 | (w1_1 << 16);
    else if (lane == 4) out_h2 = w1_2 | (e1_0 << 16);
    else if (lane == 5) out_h2 = e1_1 | (e1_2 << 16);
    *reinterpret_cast<uint32_t*>(image_band + (size_t)p_loc * 16 + (lane << 1)) = out_h2;
}
