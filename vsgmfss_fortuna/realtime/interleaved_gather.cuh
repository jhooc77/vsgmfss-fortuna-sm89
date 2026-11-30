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
    if (count > dense_threshold)
        return;
    overflow = __shfl_sync(mask, overflow, base);

    const half* src = dir ? b : a;
    const float* z_ptr = work.importance + dir * n;

    int my_src = 0;
    float my_frac = 0.f;
    float my_z = 0.f;
    if (lane < slots && lane < count) {
        Edge e = work.primary[(dir * slots + lane) * n + p];
        my_src = e.source;
        my_frac = e.fraction;
        my_z = z_ptr[my_src];
    }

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
    if (count > dense_threshold)
        return;
    overflow = __shfl_sync(mask, overflow, base);

    const half* src = dir ? b : a;
    const float* z_ptr = work.importance + dir * n;

    int my_src = 0;
    float my_frac = 0.f;
    float my_z = 0.f;
    if (lane < slots && lane < count) {
        Edge e = work.primary[(dir * slots + lane) * n + p];
        my_src = e.source;
        my_frac = e.fraction;
        my_z = z_ptr[my_src];
    }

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
