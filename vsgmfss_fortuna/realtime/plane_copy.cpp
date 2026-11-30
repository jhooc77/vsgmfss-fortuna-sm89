#include <cstdint>
#include <cstring>
#include <immintrin.h>

template <bool NonTemporal>
static void copy_plane(unsigned char* dst, size_t dst_stride, const unsigned char* src,
                       size_t src_stride, size_t width, size_t height) {
    if (width == src_stride && width == dst_stride) {
        width *= height;
        height = 1;
    }
    for (size_t row = 0; row < height; ++row, src += src_stride, dst += dst_stride) {
        size_t k = 0;
        if ((reinterpret_cast<uintptr_t>(dst) & 31) == 0) {
            for (; k + 128 <= width; k += 128) {
                __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k));
                __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k + 32));
                __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k + 64));
                __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k + 96));
                if constexpr (NonTemporal) {
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k), a);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k + 32), b);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k + 64), c);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k + 96), d);
                } else {
                    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k), a);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k + 32), b);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k + 64), c);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k + 96), d);
                }
            }
        }
        if (width != k) std::memcpy(dst + k, src + k, width - k);
    }
}

extern "C" __declspec(dllexport) void copy_420(
    unsigned char* packed, unsigned char* y, unsigned char* u, unsigned char* v,
    size_t ys, size_t us, size_t vs, size_t row_bytes, size_t height, int unpack) {
    unsigned char* planes[3] = {y, u, v};
    size_t strides[3] = {ys, us, vs};
    for (int i = 0; i < 3; ++i) {
        size_t width = i == 0 ? row_bytes : row_bytes / 2;
        size_t rows = i == 0 ? height : height / 2;
        if (unpack) copy_plane<false>(planes[i], strides[i], packed, width, width, rows);
        else copy_plane<true>(packed, width, planes[i], strides[i], width, rows);
        packed += width * rows;
    }
    if (!unpack) _mm_sfence();
}
