// Copyright (C) 2024 - 2026 Intel Corporation
// This software and the related documents are Intel copyrighted materials,
// and your use of them is governed by the express license under which they
// were provided to you ("License"). Unless the License provides otherwise,
// you may not use, modify, copy, publish, distribute, disclose or transmit
// this software or the related documents without Intel's prior written
// permission.
//
// This software and the related documents are provided as is, with no
// express or implied warranties, other than those that are expressly stated
// in the License.
#include "gate-up.hpp"

#ifdef GGML_SYCL_GATE_UP_FUSION
#    include <atomic>
#    include <sycl/ext/intel/esimd.hpp>
#    include <sycl/ext/intel/experimental/esimd/memory.hpp>
#    include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#    ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
#        include <level_zero/ze_api.h>

#        include <sycl/ext/oneapi/backend/level_zero.hpp>
#    endif

namespace {

using namespace sycl::ext::intel::esimd;
using fp16   = sycl::half;
namespace ex = sycl::ext::intel::experimental::esimd;

using ptl::gate_up_activate;

template <int M, int SplitK, int OutputTiles> struct ffn_gate_up_vq4k_kernel {
    static constexpr uint32_t slm_bytes = SplitK == 1 ? 0 : OutputTiles * SplitK * M * 32 * sizeof(float);
    static_assert(M >= 1 && M <= 8);
    static_assert(SplitK == 1 || SplitK >= M);
    static_assert(slm_bytes <= 8 * M * 32 * sizeof(float));

    const uint8_t * gate;
    const uint8_t * up;
    const float *   input;
    float *         output;
    uint32_t        columns;
    uint32_t        rows;
    ggml_glu_op     activation;
    bool            gate_reordered;
    bool            up_reordered;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }; }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        const uint32_t      blocks        = columns / 256;
        const size_t        elements      = size_t(columns) * rows;
        const uint32_t      local         = item.get_local_id(0);
        const uint32_t      output_tile   = local / SplitK;
        const uint32_t      split         = local % SplitK;
        const uint32_t      n             = (item.get_group(0) * OutputTiles + output_tile) * 16;
        const uint32_t      metadata_half = n % 32;
        // const uint8_t *     matrices[2]   = { gate, up };
        simd<float, M * 16> accum_gate    = 0.0f;
        simd<float, M * 16> accum_up      = 0.0f;
        simd<uint32_t, 16>  row_offsets(n * (columns / 2), columns / 2);
        if constexpr (SplitK > 1) {
            slm_init(slm_bytes);
        }
        const uint8_t * gate_scales = gate + elements / 2;
        const fp16 *    gate_d      = reinterpret_cast<const fp16 *>(gate_scales + elements / 256 * 12);
        const fp16 *    gate_dmin   = gate_d + elements / 256;

        const uint8_t * up_scales = up + elements / 2;
        const fp16 *    up_d      = reinterpret_cast<const fp16 *>(up_scales + elements / 256 * 12);
        const fp16 *    up_dmin   = up_d + elements / 256;
        for (uint32_t kb = split; kb < blocks; kb += SplitK) {
            const uint32_t     meta = (n / 32) * blocks + kb;
            simd<uint8_t, 192> gate_metadata;
            simd<uint8_t, 192> up_metadata;
            simd<fp16, 16>     gate_delta, gate_minimum, up_delta, up_minimum;
#    pragma unroll
            for (uint32_t byte = 0; byte < 12; ++byte) {
                gate_metadata.select<16, 1>(byte * 16) = block_load<uint8_t, 16>(gate_scales + (meta * 12 + byte) * 32 + metadata_half);
            }
#    pragma unroll
            for (uint32_t byte = 0; byte < 12; ++byte) {
                up_metadata.select<16, 1>(byte * 16) = block_load<uint8_t, 16>(up_scales + (meta * 12 + byte) * 32 + metadata_half);
            }
            gate_delta   = block_load<fp16, 16>(gate_d + meta * 32 + metadata_half);
            gate_minimum = block_load<fp16, 16>(gate_dmin + meta * 32 + metadata_half);
            up_delta     = block_load<fp16, 16>(up_d + meta * 32 + metadata_half);
            up_minimum   = block_load<fp16, 16>(up_dmin + meta * 32 + metadata_half);

#    pragma unroll
            for (uint32_t group = 0; group < 8; ++group) {
                simd<fp16, 256>    gate_low, up_low, gate_high, up_high;
                simd<uint32_t, 16> offsets = row_offsets + kb * 128 + group * 16;

                simd<uint8_t, 256> gate_packed;
                gate_packed.bit_cast_view<uint32_t>() = ex::lsc_gather<uint32_t, 4, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 16, uint32_t>(reinterpret_cast<const uint32_t *>(gate), offsets);
                simd<uint8_t, 256> gate_quant;
#    pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gate_quant.bit_cast_view<uint16_t>().select<16, 1>(j * 32)      = gate_packed.bit_cast_view<uint16_t>().select<16, 2>(j * 32);
                    gate_quant.bit_cast_view<uint16_t>().select<16, 1>(j * 32 + 16) = gate_packed.bit_cast_view<uint16_t>().select<16, 2>(j * 32 + 1);
                }
                simd<uint8_t, 16> gate_sc, gate_mn;
                if (group < 4) {
                    gate_sc = gate_metadata.select<16, 1>(group * 16) & 63;
                    gate_mn = gate_metadata.select<16, 1>((group + 4) * 16) & 63;
                } else {
                    gate_sc = (gate_metadata.select<16, 1>((group + 4) * 16) & 15) | ((gate_metadata.select<16, 1>((group - 4) * 16) >> 6) << 4);
                    gate_mn = (gate_metadata.select<16, 1>((group + 4) * 16) >> 4) | ((gate_metadata.select<16, 1>(group * 16) >> 6) << 4);
                }
                const simd<fp16, 16> s = gate_delta * simd<fp16, 16>(gate_sc);
                const simd<fp16, 16> z = gate_minimum * simd<fp16, 16>(gate_mn) * fp16(-1);
                simd<fp16, 32>       gate_scale, gate_bias;
                gate_scale.select<16, 2>(0) = s;
                gate_scale.select<16, 2>(1) = s;
                gate_bias.select<16, 2>(0)  = z;
                gate_bias.select<16, 2>(1)  = z;
                gate_low                    = gate_quant & 15;
                gate_high                   = gate_quant >> 4;
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    gate_low.select<32, 1>(j * 32)  = gate_low.select<32, 1>(j * 32) * gate_scale + gate_bias;
                    gate_high.select<32, 1>(j * 32) = gate_high.select<32, 1>(j * 32) * gate_scale + gate_bias;
                }

                simd<uint8_t, 256> up_packed;
                up_packed.bit_cast_view<uint32_t>() = ex::lsc_gather<uint32_t, 4, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 16, uint32_t>(reinterpret_cast<const uint32_t *>(up), offsets);
                simd<uint8_t, 256> up_quant;
#    pragma unroll
                for (int j = 0; j < 4; ++j) {
                    up_quant.bit_cast_view<uint16_t>().select<16, 1>(j * 32)      = up_packed.bit_cast_view<uint16_t>().select<16, 2>(j * 32);
                    up_quant.bit_cast_view<uint16_t>().select<16, 1>(j * 32 + 16) = up_packed.bit_cast_view<uint16_t>().select<16, 2>(j * 32 + 1);
                }
                simd<uint8_t, 16> up_sc, up_mn;
                if (group < 4) {
                    up_sc = up_metadata.select<16, 1>(group * 16) & 63;
                    up_mn = up_metadata.select<16, 1>((group + 4) * 16) & 63;
                } else {
                    up_sc = (up_metadata.select<16, 1>((group + 4) * 16) & 15) | ((up_metadata.select<16, 1>((group - 4) * 16) >> 6) << 4);
                    up_mn = (up_metadata.select<16, 1>((group + 4) * 16) >> 4) | ((up_metadata.select<16, 1>(group * 16) >> 6) << 4);
                }
                const simd<fp16, 16> up_s = up_delta * simd<fp16, 16>(up_sc);
                const simd<fp16, 16> up_z = up_minimum * simd<fp16, 16>(up_mn) * fp16(-1);
                simd<fp16, 32>       up_scale, up_bias;
                up_scale.select<16, 2>(0) = up_s;
                up_scale.select<16, 2>(1) = up_s;
                up_bias.select<16, 2>(0)  = up_z;
                up_bias.select<16, 2>(1)  = up_z;
                up_low                    = up_quant & 15;
                up_high                   = up_quant >> 4;
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    up_low.select<32, 1>(j * 32)  = up_low.select<32, 1>(j * 32) * up_scale + up_bias;
                    up_high.select<32, 1>(j * 32) = up_high.select<32, 1>(j * 32) * up_scale + up_bias;
                }

                simd<fp16, M * 16> a_low, a_high;
#    pragma unroll
                for (int m = 0; m < M; ++m) {
                    simd<float, 32> x                     = block_load<float, 32>(input + size_t(m) * columns + kb * 256 + group * 32);
                    a_low.template select<16, 1>(m * 16)  = x.select<16, 1>(0);
                    a_high.template select<16, 1>(m * 16) = x.select<16, 1>(16);
                }

                accum_gate = xmx::dpas<8, M, float, float, fp16, fp16>(accum_gate, gate_low, a_low);
                accum_up   = xmx::dpas<8, M, float, float, fp16, fp16>(accum_up, up_low, a_low);
                accum_gate = xmx::dpas<8, M, float, float, fp16, fp16>(accum_gate, gate_high, a_high);
                accum_up   = xmx::dpas<8, M, float, float, fp16, fp16>(accum_up, up_high, a_high);
            }
        } 
        if constexpr (SplitK > 1) {
#    pragma unroll
            for (int m = 0; m < M; ++m) {
                simd<float, 32> pair;
                pair.select<16, 1>(0)  = accum_gate.template select<16, 1>(m * 16);
                pair.select<16, 1>(16) = accum_up.template select<16, 1>(m * 16);
                slm_block_store<float, 32>(((output_tile * SplitK + split) * M + m) * 32 * sizeof(float), pair);
            }
            barrier();
            if (split < M) {
                simd<float, 32> pair = 0;
#    pragma unroll
                for (int s = 0; s < SplitK; ++s) {
                    pair += slm_block_load<float, 32>(((output_tile * SplitK + s) * M + split) * 32 * sizeof(float));
                }
                simd<float, 16> g = pair.select<16, 1>(0);
                simd<float, 16> u = pair.select<16, 1>(16);
                block_store<float, 16>(output + size_t(split) * rows + n, gate_up_activate(g, u, activation));
            }
        } else {
#    pragma unroll
            for (int m = 0; m < M; ++m) {
                simd<float, 16> g = accum_gate.template select<16, 1>(m * 16);
                simd<float, 16> u = accum_up.template select<16, 1>(m * 16);
                block_store<float, 16>(output + size_t(m) * rows + n, gate_up_activate(g, u, activation));
            }
        }
    }
};

template <int M, int SplitK, int OutputTiles> void submit_decode_q4k(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, ggml_tensor * output, ggml_glu_op activation) {
    using kernel_type          = ffn_gate_up_vq4k_kernel<M, SplitK, OutputTiles>;
    constexpr uint32_t local   = SplitK * OutputTiles;
    const uint32_t     columns = uint32_t(gate->ne[0]);
    const uint32_t     rows    = uint32_t(gate->ne[1]);
    const uint32_t     groups  = rows / (16 * OutputTiles);
    GGML_ASSERT(rows % (16 * OutputTiles) == 0);
    ctx.stream()->parallel_for(sycl::nd_range<1>(groups * local, local),
                               kernel_type{ static_cast<const uint8_t *>(gate->data), static_cast<const uint8_t *>(up->data), static_cast<const float *>(input->data), static_cast<float *>(output->data), columns, rows, activation,
                                            static_cast<const ggml_tensor_extra_gpu *>(gate->extra)->optimized_feature.reorder, static_cast<const ggml_tensor_extra_gpu *>(up->extra)->optimized_feature.reorder });
    GGML_SYCL_DEBUG("%s: full dense decode M=%d split=%d output_tiles=%d groups=%u local=%u slm=%u\n", __func__, M, SplitK, OutputTiles, groups, local, kernel_type::slm_bytes);
}

// Q8_0 block layout and dequantization follow qk-gemm.cpp::gemv_q80_kernel.
template <int M> struct ffn_gate_up_vq80_kernel {
    static constexpr uint32_t split_k   = 8;
    static constexpr uint32_t slm_bytes = split_k * M * 32 * sizeof(float);
    static_assert(M >= 1 && M <= 8);

    const int8_t * gate;
    const int8_t * up;
    const fp16 *   gate_scales;
    const fp16 *   up_scales;
    const float *  input;
    float *        output;
    uint32_t       columns;
    uint32_t       rows;
    ggml_glu_op    activation;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }; }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        slm_init(slm_bytes);
        const uint32_t      split    = item.get_local_id(0);
        const uint32_t      n        = item.get_group(0) * 16;
        const uint32_t      blocks   = columns / 32;
        simd<float, M * 16> gate_sum = 0.0f;
        simd<float, M * 16> up_sum   = 0.0f;
        for (uint32_t k = split; k < blocks; k += split_k) {
            const size_t      block      = size_t(n / 16) * blocks + k;
            simd<int8_t, 512> gate_quant = block_load<int8_t, 512>(gate + block * 512);
            simd<int8_t, 512> up_quant   = block_load<int8_t, 512>(up + block * 512);
            simd<fp16, 16>    gate_scale = block_load<fp16, 16>(gate_scales + block * 16);
            simd<fp16, 16>    up_scale   = block_load<fp16, 16>(up_scales + block * 16);
            simd<fp16, 32>    gate_pairs, up_pairs;
            gate_pairs.select<16, 2>(0) = gate_scale;
            gate_pairs.select<16, 2>(1) = gate_scale;
            up_pairs.select<16, 2>(0)   = up_scale;
            up_pairs.select<16, 2>(1)   = up_scale;
            simd<fp16, 256> gate_low    = gate_quant.select<256, 1>(0);
            simd<fp16, 256> gate_high   = gate_quant.select<256, 1>(256);
            simd<fp16, 256> up_low      = up_quant.select<256, 1>(0);
            simd<fp16, 256> up_high     = up_quant.select<256, 1>(256);
#    pragma unroll
            for (int j = 0; j < 8; ++j) {
                gate_low.select<32, 1>(j * 32) *= gate_pairs;
                gate_high.select<32, 1>(j * 32) *= gate_pairs;
                up_low.select<32, 1>(j * 32) *= up_pairs;
                up_high.select<32, 1>(j * 32) *= up_pairs;
            }
            simd<fp16, M * 16> a_low, a_high;
#    pragma unroll
            for (int m = 0; m < M; ++m) {
                simd<float, 32> x                     = block_load<float, 32>(input + size_t(m) * columns + k * 32);
                a_low.template select<16, 1>(m * 16)  = x.select<16, 1>(0);
                a_high.template select<16, 1>(m * 16) = x.select<16, 1>(16);
            }
            gate_sum = xmx::dpas<8, M, float, float, fp16, fp16>(gate_sum, gate_low, a_low);
            up_sum   = xmx::dpas<8, M, float, float, fp16, fp16>(up_sum, up_low, a_low);
            gate_sum = xmx::dpas<8, M, float, float, fp16, fp16>(gate_sum, gate_high, a_high);
            up_sum   = xmx::dpas<8, M, float, float, fp16, fp16>(up_sum, up_high, a_high);
        }
#    pragma unroll
        for (int m = 0; m < M; ++m) {
            simd<float, 32> pair;
            pair.select<16, 1>(0)  = gate_sum.template select<16, 1>(m * 16);
            pair.select<16, 1>(16) = up_sum.template select<16, 1>(m * 16);
            slm_block_store<float, 32>((split * M + m) * 32 * sizeof(float), pair);
        }
        barrier();
        if (split < M) {
            simd<float, 32> pair = 0.0f;
#    pragma unroll
            for (int s = 0; s < split_k; ++s) {
                pair += slm_block_load<float, 32>((s * M + split) * 32 * sizeof(float));
            }
            simd<float, 16> g = pair.select<16, 1>(0);
            simd<float, 16> u = pair.select<16, 1>(16);
            block_store<float, 16>(output + size_t(split) * rows + n, gate_up_activate(g, u, activation));
        }
    }
};

template <int M> void submit_decode_q80(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, ggml_tensor * output, ggml_glu_op activation) {
    using kernel_type        = ffn_gate_up_vq80_kernel<M>;
    const auto *   gate_data = static_cast<const int8_t *>(gate->data);
    const auto *   up_data   = static_cast<const int8_t *>(up->data);
    const uint32_t columns   = uint32_t(gate->ne[0]);
    const uint32_t rows      = uint32_t(gate->ne[1]);
    const size_t   elements  = size_t(columns) * rows;
    ctx.stream()->parallel_for(sycl::nd_range<1>(size_t(rows / 16) * kernel_type::split_k, kernel_type::split_k),
                               kernel_type{ gate_data, up_data, reinterpret_cast<const fp16 *>(gate_data + elements), reinterpret_cast<const fp16 *>(up_data + elements), static_cast<const float *>(input->data),
                                            static_cast<float *>(output->data), columns, rows, activation });
    GGML_SYCL_DEBUG("%s: M=%d split=%u slm=%u\n", __func__, M, kernel_type::split_k, kernel_type::slm_bytes);
}

template <int M> struct ffn_gate_up_vq5k_kernel {
    static_assert(M >= 1 && M <= 8);
    const uint8_t * gate;
    const uint8_t * up;
    const float *   input;
    float *         output;
    uint32_t        columns, rows;
    ggml_glu_op     activation;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }; }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        slm_init(8 * M * 32 * sizeof(float));
        const uint32_t      split    = item.get_local_id(0);
        const uint32_t      n        = item.get_group(0) * 16;
        simd<float, M * 16> gate_sum = 0, up_sum = 0;
        for (uint32_t kb = split; kb < columns / 256; kb += 8) {
            const uint8_t *    matrices[2] = { gate, up };
            const size_t       elements    = size_t(columns) * rows;
            const size_t       meta        = size_t(n / 32) * (columns / 256) + kb;
            simd<uint8_t, 192> metadata[2];
            simd<fp16, 16>     delta[2], minimum[2];
#    pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint8_t *    scales = matrices[p] + elements / 2 + elements / 8;
                simd<uint32_t, 32> offsets(0, 1);
                offsets = (offsets / 4) * 32 + (offsets % 4) * 4 + n % 32;
                metadata[p].bit_cast_view<uint32_t>().select<32, 1>(0) =
                    ex::lsc_gather<uint32_t, 1, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 32, uint32_t>(reinterpret_cast<const uint32_t *>(scales + meta * 384), offsets);
                simd<uint32_t, 16> last = offsets.select<16, 1>(0) + 8 * 32;
                metadata[p].bit_cast_view<uint32_t>().select<16, 1>(32) =
                    ex::lsc_gather<uint32_t, 1, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 16, uint32_t>(reinterpret_cast<const uint32_t *>(scales + meta * 384), last);
                const fp16 * d = reinterpret_cast<const fp16 *>(scales + elements / 256 * 12);
                delta[p]       = block_load<fp16, 16>(d + meta * 32 + n % 32);
                minimum[p]     = block_load<fp16, 16>(d + elements / 256 + meta * 32 + n % 32) * fp16(-1);
            }
#    pragma unroll
            for (uint32_t group = 0; group < 8; ++group) {
                simd<fp16, 256> b[2][2];
#    pragma unroll
                for (int p = 0; p < 2; ++p) {
                    simd<uint32_t, 16> offsets(n * (columns / 2) + kb * 128 + group * 16, columns / 2);
                    simd<uint8_t, 256> packed, quant;
                    packed.bit_cast_view<uint32_t>() = ex::lsc_gather<uint32_t, 4, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 16, uint32_t>(reinterpret_cast<const uint32_t *>(matrices[p]), offsets);
#    pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        quant.bit_cast_view<uint16_t>().select<16, 1>(j * 32)      = packed.bit_cast_view<uint16_t>().select<16, 2>(j * 32);
                        quant.bit_cast_view<uint16_t>().select<16, 1>(j * 32 + 16) = packed.bit_cast_view<uint16_t>().select<16, 2>(j * 32 + 1);
                    }
                    simd<uint8_t, 16> sc, mn;
                    if (group < 4) {
                        sc = metadata[p].select<16, 1>(group * 16) & 63;
                        mn = metadata[p].select<16, 1>((group + 4) * 16) & 63;
                    } else {
                        sc = (metadata[p].select<16, 1>((group + 4) * 16) & 15) | ((metadata[p].select<16, 1>((group - 4) * 16) >> 6) << 4);
                        mn = (metadata[p].select<16, 1>((group + 4) * 16) >> 4) | ((metadata[p].select<16, 1>(group * 16) >> 6) << 4);
                    }
                    simd<fp16, 16> s = delta[p] * simd<fp16, 16>(sc), z = minimum[p] * simd<fp16, 16>(mn);
                    simd<fp16, 32> scale, bias;
                    scale.select<16, 2>(0) = s;
                    scale.select<16, 2>(1) = s;
                    bias.select<16, 2>(0)  = z;
                    bias.select<16, 2>(1)  = z;
#    pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        simd<uint16_t, 16> qh = block_load<uint16_t, 16>(reinterpret_cast<const uint16_t *>(matrices[p] + elements / 2) + (meta * 8 + group) * 64 + half * 32 + n % 32);
#    pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            simd<uint16_t, 16> pair          = quant.bit_cast_view<uint16_t>().select<16, 1>(j * 16);
                            pair                             = ((pair >> (half * 4)) & 0x0f0f) | (((qh >> j) & 0x0101) << 4);
                            b[p][half].select<32, 1>(j * 32) = simd<fp16, 32>(pair.bit_cast_view<uint8_t>()) * scale + bias;
                        }
                    }
                }
                simd<fp16, M * 16> a_low, a_high;
#    pragma unroll
                for (int m = 0; m < M; ++m) {
                    simd<float, 32> x                     = block_load<float, 32>(input + size_t(m) * columns + kb * 256 + group * 32);
                    a_low.template select<16, 1>(m * 16)  = x.select<16, 1>(0);
                    a_high.template select<16, 1>(m * 16) = x.select<16, 1>(16);
                }
                gate_sum = xmx::dpas<8, M, float, float, fp16, fp16>(gate_sum, b[0][0], a_low);
                up_sum   = xmx::dpas<8, M, float, float, fp16, fp16>(up_sum, b[1][0], a_low);
                gate_sum = xmx::dpas<8, M, float, float, fp16, fp16>(gate_sum, b[0][1], a_high);
                up_sum   = xmx::dpas<8, M, float, float, fp16, fp16>(up_sum, b[1][1], a_high);
            }
        }
#    pragma unroll
        for (int m = 0; m < M; ++m) {
            simd<float, 32> pair;
            pair.select<16, 1>(0)  = gate_sum.template select<16, 1>(m * 16);
            pair.select<16, 1>(16) = up_sum.template select<16, 1>(m * 16);
            slm_block_store<float, 32>((split * M + m) * 32 * sizeof(float), pair);
        }
        barrier();
        if (split < M) {
            simd<float, 32> pair = 0;
#    pragma unroll
            for (int s = 0; s < 8; ++s) {
                pair += slm_block_load<float, 32>((s * M + split) * 32 * sizeof(float));
            }
            simd<float, 16> g = pair.select<16, 1>(0), u = pair.select<16, 1>(16);
            block_store<float, 16>(output + size_t(split) * rows + n, gate_up_activate(g, u, activation));
        }
    }
};

template <int M> void submit_decode_q5k(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, ggml_tensor * output, ggml_glu_op activation) {
    ffn_gate_up_vq5k_kernel<M> kernel{
        static_cast<const uint8_t *>(gate->data), static_cast<const uint8_t *>(up->data), static_cast<const float *>(input->data), static_cast<float *>(output->data), uint32_t(gate->ne[0]), uint32_t(gate->ne[1]), activation
    };
    ctx.stream()->parallel_for(sycl::nd_range<1>(size_t(gate->ne[1] / 16) * 8, 8), kernel);
    GGML_SYCL_DEBUG("%s: M=%d\n", __func__, M);
}

template <int M> struct ffn_gate_up_vq6k_kernel {
    static_assert(M >= 1 && M <= 8);
    const uint8_t * gate;
    const uint8_t * up;
    const float *   input;
    float *         output;
    uint32_t        columns, rows;
    ggml_glu_op     activation;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }; }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        slm_init(8 * M * 32 * sizeof(float));
        const uint32_t      split       = item.get_local_id(0);
        const uint32_t      n           = item.get_group(0) * 16;
        const uint8_t *     matrices[2] = { gate, up };
        const size_t        elements    = size_t(columns) * rows;
        simd<float, M * 16> accum[2]    = { 0.0f, 0.0f };
        for (uint32_t kb = split; kb < columns / 256; kb += 8) {
            const size_t      meta = size_t(n / 32) * (columns / 256) + kb;
            simd<int8_t, 256> metadata[2];
            simd<fp16, 16>    delta[2];
#    pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int8_t *     scales = reinterpret_cast<const int8_t *>(matrices[p] + elements / 2 + elements / 4);
                simd<uint32_t, 32> offsets(0, 1);
                offsets = (offsets / 4) * 32 + (offsets % 4) * 4 + n % 32;
                metadata[p].bit_cast_view<uint32_t>().select<32, 1>(0) =
                    ex::lsc_gather<uint32_t, 1, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 32, uint32_t>(reinterpret_cast<const uint32_t *>(scales + meta * 512), offsets);
                offsets += 8 * 32;
                metadata[p].bit_cast_view<uint32_t>().select<32, 1>(32) =
                    ex::lsc_gather<uint32_t, 1, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 32, uint32_t>(reinterpret_cast<const uint32_t *>(scales + meta * 512), offsets);
                delta[p] = block_load<fp16, 16>(reinterpret_cast<const fp16 *>(scales + elements / 256 * 16) + meta * 32 + n % 32);
            }
#    pragma unroll
            for (uint32_t group = 0; group < 8; ++group) {
                simd<uint8_t, 256> quant[2];
#    pragma unroll
                for (int p = 0; p < 2; ++p) {
                    simd<uint32_t, 16> offsets(n * (columns / 2) + kb * 128 + group * 16, columns / 2);
                    simd<uint8_t, 256> packed;
                    packed.bit_cast_view<uint32_t>() = ex::lsc_gather<uint32_t, 4, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 16, uint32_t>(reinterpret_cast<const uint32_t *>(matrices[p]), offsets);
#    pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        quant[p].bit_cast_view<uint16_t>().select<16, 1>(j * 32)      = packed.bit_cast_view<uint16_t>().select<16, 2>(j * 32);
                        quant[p].bit_cast_view<uint16_t>().select<16, 1>(j * 32 + 16) = packed.bit_cast_view<uint16_t>().select<16, 2>(j * 32 + 1);
                    }
                }
#    pragma unroll
                for (int half = 0; half < 2; ++half) {
                    simd<fp16, M * 16> a;
#    pragma unroll
                    for (int m = 0; m < M; ++m) {
                        a.template select<16, 1>(m * 16) = block_load<float, 16>(input + size_t(m) * columns + kb * 256 + group * 32 + half * 16);
                    }
#    pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        simd<fp16, 16> s = delta[p] * simd<fp16, 16>(metadata[p].select<16, 1>((group * 2 + half) * 16));
                        simd<fp16, 32> scale;
                        scale.select<16, 2>(0)  = s;
                        scale.select<16, 2>(1)  = s;
                        const uint16_t *   high = reinterpret_cast<const uint16_t *>(matrices[p] + elements / 2) + (meta * 8 + group) * 128 + half * 64 + n % 32;
                        simd<uint16_t, 32> qh;
                        qh.select<16, 1>(0)  = block_load<uint16_t, 16>(high);
                        qh.select<16, 1>(16) = block_load<uint16_t, 16>(high + 32);
                        simd<fp16, 256> b;
#    pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            simd<uint16_t, 16> pair = quant[p].bit_cast_view<uint16_t>().select<16, 1>(j * 16);
                            pair                    = (((pair >> (half * 4)) << 2) & 0x3c3c) | ((qh.select<16, 1>(j / 4 * 16) << (6 - 2 * (j % 4))) & 0xc0c0);
                            // Undo the packed integer x4 without shrinking FP16 d.
                            simd<fp16, 32> values   = simd<fp16, 32>(pair.bit_cast_view<int8_t>()) * fp16(0.25f);
                            b.select<32, 1>(j * 32) = values * scale;
                        }
                        accum[p] = xmx::dpas<8, M, float, float, fp16, fp16>(accum[p], b, a);
                    }
                }
            }
        }
#    pragma unroll
        for (int m = 0; m < M; ++m) {
            simd<float, 32> pair;
            pair.select<16, 1>(0)  = accum[0].template select<16, 1>(m * 16);
            pair.select<16, 1>(16) = accum[1].template select<16, 1>(m * 16);
            slm_block_store<float, 32>((split * M + m) * 32 * sizeof(float), pair);
        }
        barrier();
        if (split < M) {
            simd<float, 32> pair = 0;
#    pragma unroll
            for (int s = 0; s < 8; ++s) {
                pair += slm_block_load<float, 32>((s * M + split) * 32 * sizeof(float));
            }
            simd<float, 16> g = pair.select<16, 1>(0), u = pair.select<16, 1>(16);
            block_store<float, 16>(output + size_t(split) * rows + n, gate_up_activate(g, u, activation));
        }
    }
};

template <int M> void submit_decode_q6k(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, ggml_tensor * output, ggml_glu_op activation) {
    ffn_gate_up_vq6k_kernel<M> kernel{
        static_cast<const uint8_t *>(gate->data), static_cast<const uint8_t *>(up->data), static_cast<const float *>(input->data), static_cast<float *>(output->data), uint32_t(gate->ne[0]), uint32_t(gate->ne[1]), activation
    };
    ctx.stream()->parallel_for(sycl::nd_range<1>(size_t(gate->ne[1] / 16) * 8, 8), kernel);
    GGML_SYCL_DEBUG("%s: M=%d\n", __func__, M);
}

template <int M, int SplitK, int OutputTiles> void submit_decode(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, ggml_tensor * output, ggml_glu_op activation) {
    switch (gate->type) {
        case GGML_TYPE_Q4_K:
            return submit_decode_q4k<M, SplitK, OutputTiles>(ctx, gate, up, input, output, activation);
        case GGML_TYPE_Q8_0:
            return submit_decode_q80<M>(ctx, gate, up, input, output, activation);
        // case GGML_TYPE_Q4_1:
        //     return submit_decode_typed<M, SplitK, OutputTiles, GGML_TYPE_Q4_1>(ctx, gate, up, input, output, activation);
        case GGML_TYPE_Q5_K:
            return submit_decode_q5k<M>(ctx, gate, up, input, output, activation);
        case GGML_TYPE_Q6_K:
            return submit_decode_q6k<M>(ctx, gate, up, input, output, activation);
        default:
            GGML_ABORT("unsupported Gate/Up type");
    }
}

}  // namespace
#endif

namespace ptl {

bool ffn_gate_up_vq(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, ggml_tensor * output, ggml_glu_op activation) {
#ifndef GGML_SYCL_GATE_UP_FUSION
    GGML_UNUSED(ctx);
    GGML_UNUSED(gate);
    GGML_UNUSED(up);
    GGML_UNUSED(input);
    GGML_UNUSED(output);
    GGML_UNUSED(activation);
    return false;
#else
    const int64_t tokens  = input->ne[1];
    const int64_t columns = gate->ne[0];
    const int64_t rows    = gate->ne[1];
    if ((gate->type != GGML_TYPE_Q4_K && gate->type != GGML_TYPE_Q8_0 && gate->type != GGML_TYPE_Q5_K && gate->type != GGML_TYPE_Q6_K)|| tokens > 8 || (activation != GGML_GLU_OP_GEGLU && activation != GGML_GLU_OP_SWIGLU)) {
        return false;
    }
    if (columns <= 0 || columns % ggml_blck_size(gate->type) || rows <= 0 || rows % 32 || input->ne[0] != columns || up->ne[0] != columns || up->ne[1] != rows ||
        output->ne[0] != rows || output->ne[1] != tokens) {
        return false;
    }
    switch (tokens) {
        case 1:
            submit_decode<1, 8, 1>(ctx, gate, up, input, output, activation);
            break;
        case 2:
            submit_decode<2, 8, 1>(ctx, gate, up, input, output, activation);
            break;
        case 3:
            submit_decode<3, 8, 1>(ctx, gate, up, input, output, activation);
            break;
        case 4:
            submit_decode<4, 8, 1>(ctx, gate, up, input, output, activation);
            break;
        case 5:
            submit_decode<5, 8, 1>(ctx, gate, up, input, output, activation);
            break;
        case 6:
            submit_decode<6, 8, 1>(ctx, gate, up, input, output, activation);
            break;
        case 7:
            submit_decode<7, 8, 1>(ctx, gate, up, input, output, activation);
            break;
        case 8:
            submit_decode<8, 8, 1>(ctx, gate, up, input, output, activation);
            break;
    }
    return true;
#endif
}

}  // namespace ptl
