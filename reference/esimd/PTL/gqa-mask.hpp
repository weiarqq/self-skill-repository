#pragma once

#include "gqa.hpp"

#include <limits>
#include <sycl/ext/intel/esimd.hpp>

namespace ptl_mask {

using namespace sycl::ext::intel::esimd;
constexpr float negative_infinity = -std::numeric_limits<float>::infinity();

template <int Width> ESIMD_INLINE simd<float, Width> load(const uint8_t * mask, size_t stride, uint32_t row, uint32_t begin, uint32_t kv_len) {
    using T = sycl::half;
    if (begin >= kv_len) {
        return simd<float, Width>(negative_infinity);
    }
    const auto *       data = reinterpret_cast<const T *>(mask + size_t(row) * stride) + begin;
    simd<float, Width> result;
    if (begin + Width <= kv_len) {
        result = block_load<T, Width>(data, overaligned_tag<sizeof(T)>{});
    } else {
        simd<uint32_t, Width> index(0, 1);
        auto                  valid = index + begin < kv_len;
        result                      = gather<T, Width>(data, index * uint32_t(sizeof(T)), valid);
        result.merge(negative_infinity, !valid);
    }
    return result;
}

template <int Width> ESIMD_INLINE simd<float, Width> load(const uint8_t * mask, ptl_gqa_mask info, uint32_t row, uint32_t begin, uint32_t kv_len) {
    return load<Width>(mask, info.stride, row, begin, kv_len);
}

template <int Width> ESIMD_INLINE bool visible(const uint8_t * mask, ptl_gqa_mask info, uint32_t row, uint32_t begin, uint32_t kv_len) {
    return hmax<float, float, Width>(load<Width>(mask, info, row, begin, kv_len)) != negative_infinity;
}

template <int Width> ESIMD_INLINE simd<uint16_t, Width> apply(simd<float, Width> & scores, const uint8_t * mask, ptl_gqa_mask info, uint32_t row, uint32_t begin, uint32_t kv_len, uint32_t tokens, float exponent_scale = 1.0f) {
    simd<uint16_t, Width> invalid = 0;
    if (row >= tokens) {
        return simd<uint16_t, Width>(1);
    }
    const auto bias = load<Width>(mask, info, row, begin, kv_len);
    scores += bias * exponent_scale;
    invalid.merge(1, bias == negative_infinity);
    return invalid;
}

ESIMD_INLINE float at(const uint8_t * mask, ptl_gqa_mask info, uint32_t row, uint32_t key, uint32_t kv_len) {
    if (mask == nullptr) {
        return 0.0f;
    }
    if (info.type == GGML_TYPE_I8) {
        return (mask[size_t(row) * ((kv_len + 7) / 8) + key / 8] & (1u << (key % 8))) ? negative_infinity : 0.0f;
    }
    const uint8_t * data = mask + size_t(row) * info.stride;
    return float(reinterpret_cast<const sycl::half *>(data)[key]);
}

}  // namespace ptl_mask
