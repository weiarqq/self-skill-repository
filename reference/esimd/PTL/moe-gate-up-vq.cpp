// Copyright (C) 2024 - 2026 Intel Corporation
// This software and the related documents are Intel copyrighted materials,
// and your use of them is governed by the express license under which they
// were provided to you ("License"). Unless the License provides otherwise,
// you may not use, modify, copy, publish, distribute, disclose or transmit
// this software or the related documents without Intel's prior written
// permission.

// This software and the related documents are provided as is, with no
// express or implied warranties, other than those that are expressly stated
// in the License.
#include "gate-up.hpp"

#ifdef GGML_SYCL_GATE_UP_FUSION
#    include "qk-gemm.hpp"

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

template <ggml_glu_op Activation> struct moe_gate_up_vq4k_kernel {
    static constexpr int M      = 1;
    static constexpr int repeat = 1;
    static constexpr int slices = 1;
    static constexpr int SplitK = 2;
    const uint8_t *      gate;
    const uint8_t *      up;
    const float *        input;
    const int32_t *      selected;
    float *              output;
    uint32_t             columns;
    uint32_t             rows;
    uint32_t             topk;
    uint32_t             slots;
    size_t               gate_stride;
    size_t               up_stride;
    size_t               input_slot_stride;
    size_t               input_token_stride;
    size_t               id_stride;
    bool                 gate_reordered;
    bool                 up_reordered;
    uint32_t             weight_rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        constexpr int grf = 128;
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<grf> };
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t tile  = item.get_group(0);
        const uint32_t n     = item.get_group(1) * 16;
        const uint32_t split = item.get_local_id(1);
        if (n >= rows) {
            return;
        }

        int32_t       expert      = 0;
        const float * route_input = input;
        {
            {
                expert = selected[(tile / topk) * id_stride + tile % topk];
                route_input += size_t(tile / topk) * input_token_stride + (tile % topk % slots) * input_slot_stride;
            }
        }
        const uint8_t *          matrices[2] = { gate + size_t(expert) * gate_stride, up + size_t(expert) * up_stride };
        simd<float, repeat * 16> accum[2][slices];
#    pragma unroll
        for (int p = 0; p < 2; ++p) {
#    pragma unroll
            for (int m = 0; m < slices; ++m) {
                accum[p][m] = 0.0f;
            }
        }
        {
            slm_init(SplitK * 2 * M * 16 * sizeof(float));
        }
        const uint32_t blocks   = columns / 256;
        const size_t   elements = size_t(columns) * weight_rows;
        using scale_type        = float;
        for (uint32_t kb = split; kb < blocks; kb += SplitK) {
            const size_t         meta[2] = { size_t(n / 32) * blocks + kb, size_t((n + weight_rows - rows) / 32) * blocks + kb };
            simd<uint8_t, 192>   metadata[2];
            simd<scale_type, 16> delta[2], minimum[2];
#    pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint8_t * scales = matrices[p] + elements / 2;
                const fp16 *    d      = reinterpret_cast<const fp16 *>(scales + elements / 256 * 12);
                const fp16 *    dmin   = d + elements / 256;
                {
#    pragma unroll
                    for (int byte = 0; byte < 12; ++byte) {
                        metadata[p].select<16, 1>(byte * 16) = block_load<uint8_t, 16>(scales + meta[p] * 384 + byte * 32 + n % 32);
                    }
                }
                delta[p]   = simd<scale_type, 16>(block_load<fp16, 16>(d + meta[p] * 32 + n % 32)) * scale_type(1);
                minimum[p] = simd<scale_type, 16>(block_load<fp16, 16>(dmin + meta[p] * 32 + n % 32)) * scale_type(-1);
            }
#    pragma unroll(8)
            for (uint32_t group = 0; group < 8; ++group) {
                simd<uint8_t, 256>   quant[2];
                simd<scale_type, 32> scales[2], biases[2];
#    pragma unroll
                for (int p = 0; p < 2; ++p) {
                    simd<uint8_t, 256> packed;
                    {
                        simd<uint32_t, 16> offsets(n + p * (weight_rows - rows), 1);
                        offsets                          = offsets * (columns / 2) + kb * 128 + group * 16;
                        packed.bit_cast_view<uint32_t>() = ex::lsc_gather<uint32_t, 4, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 16, uint32_t>(reinterpret_cast<const uint32_t *>(matrices[p]), offsets);
                    }
#    pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        quant[p].bit_cast_view<uint16_t>().select<16, 1>(j * 32)      = packed.bit_cast_view<uint16_t>().select<16, 2>(j * 32);
                        quant[p].bit_cast_view<uint16_t>().select<16, 1>(j * 32 + 16) = packed.bit_cast_view<uint16_t>().select<16, 2>(j * 32 + 1);
                    }
                    simd<uint8_t, 16> sc, mn;
                    if (group < 4) {
                        sc = metadata[p].select<16, 1>(group * 16) & 63;
                        mn = metadata[p].select<16, 1>((group + 4) * 16) & 63;
                    } else {
                        sc = (metadata[p].select<16, 1>((group + 4) * 16) & 15) | ((metadata[p].select<16, 1>((group - 4) * 16) >> 6) << 4);
                        mn = (metadata[p].select<16, 1>((group + 4) * 16) >> 4) | ((metadata[p].select<16, 1>(group * 16) >> 6) << 4);
                    }
                    simd<scale_type, 16> s              = delta[p] * simd<scale_type, 16>(sc);
                    simd<scale_type, 16> z              = minimum[p] * simd<scale_type, 16>(mn);
                    scales[p].template select<16, 2>(0) = s;
                    scales[p].template select<16, 2>(1) = s;
                    biases[p].template select<16, 2>(0) = z;
                    biases[p].template select<16, 2>(1) = z;
                }
#    pragma unroll
                for (uint32_t half = 0; half < 2; ++half) {
                    simd<fp16, 256> b[2];
#    pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        simd<uint8_t, 256> q = (quant[p] >> (half * 4)) & 15;
#    pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            b[p].select<32, 1>(j * 32) = simd<scale_type, 32>(q.select<32, 1>(j * 32)) * scales[p] + biases[p];
                        }
                    }
                    const uint32_t          k = kb * 256 + group * 32 + half * 16;
                    simd<fp16, repeat * 16> a[slices];
#    pragma unroll
                    for (int m = 0; m < slices; ++m) {
                        a[m] = 0;
                        {
                            {
                                a[m] = block_load<float, 16>(route_input + k);
                            }
                        }
                    }
#    pragma unroll
                    for (int p = 0; p < 2; ++p) {
#    pragma unroll
                        for (int m = 0; m < slices; ++m) {
                            accum[p][m] = xmx::dpas<8, repeat, float, float, fp16, fp16>(accum[p][m], b[p], a[m]);
                        }
                    }
                }
            }
        }

        {
#    pragma unroll
            for (int p = 0; p < 2; ++p) {
#    pragma unroll
                for (int m = 0; m < M; ++m) {
                    slm_block_store<float, 16>(((split * 2 + p) * M + m) * 16 * sizeof(float), accum[p][0].template select<16, 1>(m * 16).read());
                }
            }
            barrier();
            if (split < M) {
                simd<float, 16> g = 0, u = 0;
#    pragma unroll
                for (int s = 0; s < SplitK; ++s) {
                    g += slm_block_load<float, 16>(((s * 2) * M + split) * 16 * sizeof(float));
                    u += slm_block_load<float, 16>(((s * 2 + 1) * M + split) * 16 * sizeof(float));
                }
                block_store<float, 16>(output + size_t(tile) * rows + n, gate_up_activate<16, Activation>(g, u));
            }
        }
    }
};

template <ggml_glu_op Activation>
void submit_moe_gate_up_vq4k(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output, uint32_t tiles, bool merged) {
    moe_gate_up_vq4k_kernel<Activation> kernel{ static_cast<const uint8_t *>(gate->data),
                                                static_cast<const uint8_t *>(up->data),
                                                static_cast<const float *>(input->data),
                                                static_cast<const int32_t *>(ids->data),
                                                static_cast<float *>(output->data),
                                                uint32_t(gate->ne[0]),
                                                uint32_t(gate->ne[1] / (merged ? 2 : 1)),
                                                uint32_t(ids->ne[0]),
                                                uint32_t(input->ne[1]),
                                                gate->nb[2],
                                                up->nb[2],
                                                input->nb[1] / sizeof(float),
                                                input->nb[2] / sizeof(float),
                                                ids->nb[1] / sizeof(int32_t),
                                                static_cast<const ggml_tensor_extra_gpu *>(gate->extra)->optimized_feature.reorder,
                                                static_cast<const ggml_tensor_extra_gpu *>(up->extra)->optimized_feature.reorder,
                                                uint32_t(gate->ne[1]) };
    ctx.stream()->parallel_for(sycl::nd_range<2>({ size_t(tiles), size_t(gate->ne[1] / (merged ? 2 : 1) / 16) * 2 }, { 1, 2 }), kernel);
}

// Q8_0 block layout and dequantization follow qk-gemm.cpp::gemv_q80_kernel.
template <ggml_glu_op Activation> struct moe_gate_up_vq80_kernel {
    static constexpr uint32_t split_k = 2;
    const int8_t *            gate;
    const int8_t *            up;
    const float *             input;
    const int32_t *           selected;
    float *                   output;
    uint32_t                  columns;
    uint32_t                  rows;
    uint32_t                  topk;
    uint32_t                  slots;
    size_t                    gate_stride;
    size_t                    up_stride;
    size_t                    input_slot_stride;
    size_t                    input_token_stride;
    size_t                    id_stride;
    uint32_t                  weight_rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> }; }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        slm_init(split_k * 32 * sizeof(float));
        const uint32_t  tile        = item.get_group(0);
        const uint32_t  n           = item.get_group(1) * 16;
        const uint32_t  split       = item.get_local_id(1);
        const int32_t   expert      = selected[(tile / topk) * id_stride + tile % topk];
        const float *   route_input = input + size_t(tile / topk) * input_token_stride + (tile % topk % slots) * input_slot_stride;
        const int8_t *  gate_data   = gate + size_t(expert) * gate_stride;
        const int8_t *  up_data     = up + size_t(expert) * up_stride;
        const size_t    elements    = size_t(columns) * weight_rows;
        const fp16 *    gate_scales = reinterpret_cast<const fp16 *>(gate_data + elements);
        const fp16 *    up_scales   = reinterpret_cast<const fp16 *>(up_data + elements);
        const uint32_t  blocks      = columns / 32;
        simd<float, 16> gate_sum = 0.0f, up_sum = 0.0f;
        for (uint32_t k = split; k < blocks; k += split_k) {
            const size_t      block      = size_t(n / 16) * blocks + k;
            const size_t      up_block   = block + size_t((weight_rows - rows) / 16) * blocks;
            simd<int8_t, 512> gate_quant = block_load<int8_t, 512>(gate_data + block * 512);
            simd<int8_t, 512> up_quant   = block_load<int8_t, 512>(up_data + up_block * 512);
            simd<fp16, 16>    gate_scale = block_load<fp16, 16>(gate_scales + block * 16);
            simd<fp16, 16>    up_scale   = block_load<fp16, 16>(up_scales + up_block * 16);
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
            simd<float, 32> x      = block_load<float, 32>(route_input + k * 32);
            simd<fp16, 16>  a_low  = x.select<16, 1>(0);
            simd<fp16, 16>  a_high = x.select<16, 1>(16);
            gate_sum               = xmx::dpas<8, 1, float, float, fp16, fp16>(gate_sum, gate_low, a_low);
            up_sum                 = xmx::dpas<8, 1, float, float, fp16, fp16>(up_sum, up_low, a_low);
            gate_sum               = xmx::dpas<8, 1, float, float, fp16, fp16>(gate_sum, gate_high, a_high);
            up_sum                 = xmx::dpas<8, 1, float, float, fp16, fp16>(up_sum, up_high, a_high);
        }
        simd<float, 32> pair;
        pair.select<16, 1>(0)  = gate_sum;
        pair.select<16, 1>(16) = up_sum;
        slm_block_store<float, 32>(split * 32 * sizeof(float), pair);
        barrier();
        if (split == 0) {
            pair              = slm_block_load<float, 32>(0) + slm_block_load<float, 32>(32 * sizeof(float));
            simd<float, 16> g = pair.select<16, 1>(0);
            simd<float, 16> u = pair.select<16, 1>(16);
            block_store<float, 16>(output + size_t(tile) * rows + n, gate_up_activate<16, Activation>(g, u));
        }
    }
};

template <ggml_glu_op Activation>
void submit_moe_gate_up_vq80(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output, uint32_t tiles, bool merged) {
    using kernel_type = moe_gate_up_vq80_kernel<Activation>;
    kernel_type kernel{ static_cast<const int8_t *>(gate->data),
                        static_cast<const int8_t *>(up->data),
                        static_cast<const float *>(input->data),
                        static_cast<const int32_t *>(ids->data),
                        static_cast<float *>(output->data),
                        uint32_t(gate->ne[0]),
                        uint32_t(gate->ne[1] / (merged ? 2 : 1)),
                        uint32_t(ids->ne[0]),
                        uint32_t(input->ne[1]),
                        gate->nb[2],
                        up->nb[2],
                        input->nb[1] / sizeof(float),
                        input->nb[2] / sizeof(float),
                        ids->nb[1] / sizeof(int32_t),
                        uint32_t(gate->ne[1]) };
    ctx.stream()->parallel_for(sycl::nd_range<2>({ size_t(tiles), size_t(gate->ne[1] / (merged ? 2 : 1) / 16) * kernel_type::split_k }, { 1, kernel_type::split_k }), kernel);
    GGML_SYCL_DEBUG("%s: activation=%d routes=%u split=%u\n", __func__, int(Activation), tiles, kernel_type::split_k);
}

template <ggml_glu_op Activation> struct moe_gate_up_vq5k_kernel {
    const uint8_t * gate;
    const uint8_t * up;
    const float *   input;
    const int32_t * selected;
    float *         output;
    uint32_t        columns, rows, topk, slots;
    size_t          gate_stride, up_stride, input_slot_stride, input_token_stride, id_stride;
    uint32_t        weight_rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> }; }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        slm_init(2 * 32 * sizeof(float));
        const uint32_t  tile        = item.get_group(0);
        const uint32_t  n           = item.get_group(1) * 16;
        const uint32_t  split       = item.get_local_id(1);
        const int32_t   expert      = selected[(tile / topk) * id_stride + tile % topk];
        const float *   route_input = input + size_t(tile / topk) * input_token_stride + (tile % topk % slots) * input_slot_stride;
        simd<float, 16> gate_sum = 0, up_sum = 0;
        for (uint32_t kb = split; kb < columns / 256; kb += 2) {
            const uint8_t *    matrices[2] = { gate + size_t(expert) * gate_stride, up + size_t(expert) * up_stride };
            const size_t       elements    = size_t(columns) * weight_rows;
            const size_t       meta[2]     = { size_t(n / 32) * (columns / 256) + kb, size_t((n + weight_rows - rows) / 32) * (columns / 256) + kb };
            simd<uint8_t, 192> metadata[2];
            simd<fp16, 16>     delta[2], minimum[2];
#    pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint8_t *    scales = matrices[p] + elements / 2 + elements / 8;
                simd<uint32_t, 32> offsets(0, 1);
                offsets = (offsets / 4) * 32 + (offsets % 4) * 4 + n % 32;
                metadata[p].bit_cast_view<uint32_t>().select<32, 1>(0) =
                    ex::lsc_gather<uint32_t, 1, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 32, uint32_t>(reinterpret_cast<const uint32_t *>(scales + meta[p] * 384), offsets);
                simd<uint32_t, 16> last = offsets.select<16, 1>(0) + 8 * 32;
                metadata[p].bit_cast_view<uint32_t>().select<16, 1>(32) =
                    ex::lsc_gather<uint32_t, 1, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 16, uint32_t>(reinterpret_cast<const uint32_t *>(scales + meta[p] * 384), last);
                const fp16 * d = reinterpret_cast<const fp16 *>(scales + elements / 256 * 12);
                delta[p]       = block_load<fp16, 16>(d + meta[p] * 32 + n % 32);
                minimum[p]     = block_load<fp16, 16>(d + elements / 256 + meta[p] * 32 + n % 32) * fp16(-1);
            }
#    pragma unroll
            for (uint32_t group = 0; group < 8; ++group) {
                simd<fp16, 256> b[2][2];
#    pragma unroll
                for (int p = 0; p < 2; ++p) {
                    simd<uint32_t, 16> offsets((n + p * (weight_rows - rows)) * (columns / 2) + kb * 128 + group * 16, columns / 2);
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
                        simd<uint16_t, 16> qh = block_load<uint16_t, 16>(reinterpret_cast<const uint16_t *>(matrices[p] + elements / 2) + (meta[p] * 8 + group) * 64 + half * 32 + n % 32);
#    pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            simd<uint16_t, 16> pair          = quant.bit_cast_view<uint16_t>().select<16, 1>(j * 16);
                            pair                             = ((pair >> (half * 4)) & 0x0f0f) | (((qh >> j) & 0x0101) << 4);
                            b[p][half].select<32, 1>(j * 32) = simd<fp16, 32>(pair.bit_cast_view<uint8_t>()) * scale + bias;
                        }
                    }
                }
                simd<float, 32> x     = block_load<float, 32>(route_input + kb * 256 + group * 32);
                simd<fp16, 16>  a_low = x.select<16, 1>(0), a_high = x.select<16, 1>(16);
                gate_sum = xmx::dpas<8, 1, float, float, fp16, fp16>(gate_sum, b[0][0], a_low);
                up_sum   = xmx::dpas<8, 1, float, float, fp16, fp16>(up_sum, b[1][0], a_low);
                gate_sum = xmx::dpas<8, 1, float, float, fp16, fp16>(gate_sum, b[0][1], a_high);
                up_sum   = xmx::dpas<8, 1, float, float, fp16, fp16>(up_sum, b[1][1], a_high);
            }
        }
        simd<float, 32> pair;
        pair.select<16, 1>(0)  = gate_sum;
        pair.select<16, 1>(16) = up_sum;
        slm_block_store<float, 32>(split * 32 * sizeof(float), pair);
        barrier();
        if (split == 0) {
            pair              = slm_block_load<float, 32>(0) + slm_block_load<float, 32>(32 * sizeof(float));
            simd<float, 16> g = pair.select<16, 1>(0), u = pair.select<16, 1>(16);
            block_store<float, 16>(output + size_t(tile) * rows + n, gate_up_activate<16, Activation>(g, u));
        }
    }
};

template <ggml_glu_op Activation>
void submit_moe_gate_up_vq5k(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output, uint32_t tiles, bool merged) {
    moe_gate_up_vq5k_kernel<Activation> kernel{ static_cast<const uint8_t *>(gate->data),
                                                static_cast<const uint8_t *>(up->data),
                                                static_cast<const float *>(input->data),
                                                static_cast<const int32_t *>(ids->data),
                                                static_cast<float *>(output->data),
                                                uint32_t(gate->ne[0]),
                                                uint32_t(gate->ne[1] / (merged ? 2 : 1)),
                                                uint32_t(ids->ne[0]),
                                                uint32_t(input->ne[1]),
                                                gate->nb[2],
                                                up->nb[2],
                                                input->nb[1] / sizeof(float),
                                                input->nb[2] / sizeof(float),
                                                ids->nb[1] / sizeof(int32_t),
                                                uint32_t(gate->ne[1]) };
    ctx.stream()->parallel_for(sycl::nd_range<2>({ size_t(tiles), size_t(gate->ne[1] / (merged ? 2 : 1) / 16) * 2 }, { 1, 2 }), kernel);
    GGML_SYCL_DEBUG("%s: activation=%d routes=%u\n", __func__, int(Activation), tiles);
}

template <ggml_glu_op Activation> struct moe_gate_up_vq6k_kernel {
    const uint8_t * gate;
    const uint8_t * up;
    const float *   input;
    const int32_t * selected;
    float *         output;
    uint32_t        columns, rows, topk, slots;
    size_t          gate_stride, up_stride, input_slot_stride, input_token_stride, id_stride;
    uint32_t        weight_rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> }; }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        slm_init(2 * 32 * sizeof(float));
        const uint32_t  tile        = item.get_group(0);
        const uint32_t  n           = item.get_group(1) * 16;
        const uint32_t  split       = item.get_local_id(1);
        const int32_t   expert      = selected[(tile / topk) * id_stride + tile % topk];
        const float *   route_input = input + size_t(tile / topk) * input_token_stride + (tile % topk % slots) * input_slot_stride;
        const uint8_t * matrices[2] = { gate + size_t(expert) * gate_stride, up + size_t(expert) * up_stride };
        const size_t    elements    = size_t(columns) * weight_rows;
        simd<float, 16> accum[2]    = { 0.0f, 0.0f };
        for (uint32_t kb = split; kb < columns / 256; kb += 2) {
            const size_t      meta[2] = { size_t(n / 32) * (columns / 256) + kb, size_t((n + weight_rows - rows) / 32) * (columns / 256) + kb };
            simd<int8_t, 256> metadata[2];
            simd<fp16, 16>    delta[2];
#    pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int8_t *     scales = reinterpret_cast<const int8_t *>(matrices[p] + elements / 2 + elements / 4);
                simd<uint32_t, 32> offsets(0, 1);
                offsets = (offsets / 4) * 32 + (offsets % 4) * 4 + n % 32;
                metadata[p].bit_cast_view<uint32_t>().select<32, 1>(0) =
                    ex::lsc_gather<uint32_t, 1, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 32, uint32_t>(reinterpret_cast<const uint32_t *>(scales + meta[p] * 512), offsets);
                offsets += 8 * 32;
                metadata[p].bit_cast_view<uint32_t>().select<32, 1>(32) =
                    ex::lsc_gather<uint32_t, 1, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 32, uint32_t>(reinterpret_cast<const uint32_t *>(scales + meta[p] * 512), offsets);
                delta[p] = block_load<fp16, 16>(reinterpret_cast<const fp16 *>(scales + elements / 256 * 16) + meta[p] * 32 + n % 32);
            }
#    pragma unroll
            for (uint32_t group = 0; group < 8; ++group) {
                simd<uint8_t, 256> quant[2];
#    pragma unroll
                for (int p = 0; p < 2; ++p) {
                    simd<uint32_t, 16> offsets((n + p * (weight_rows - rows)) * (columns / 2) + kb * 128 + group * 16, columns / 2);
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
                    simd<fp16, 16> a = block_load<float, 16>(route_input + kb * 256 + group * 32 + half * 16);
#    pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        simd<fp16, 16> s = delta[p] * simd<fp16, 16>(metadata[p].select<16, 1>((group * 2 + half) * 16));
                        simd<fp16, 32> scale;
                        scale.select<16, 2>(0)  = s;
                        scale.select<16, 2>(1)  = s;
                        const uint16_t *   high = reinterpret_cast<const uint16_t *>(matrices[p] + elements / 2) + (meta[p] * 8 + group) * 128 + half * 64 + n % 32;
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
                        accum[p] = xmx::dpas<8, 1, float, float, fp16, fp16>(accum[p], b, a);
                    }
                }
            }
        }
        simd<float, 32> pair;
        pair.select<16, 1>(0)  = accum[0];
        pair.select<16, 1>(16) = accum[1];
        slm_block_store<float, 32>(split * 32 * sizeof(float), pair);
        barrier();
        if (split == 0) {
            pair              = slm_block_load<float, 32>(0) + slm_block_load<float, 32>(32 * sizeof(float));
            simd<float, 16> g = pair.select<16, 1>(0), u = pair.select<16, 1>(16);
            block_store<float, 16>(output + size_t(tile) * rows + n, gate_up_activate<16, Activation>(g, u));
        }
    }
};

template <ggml_glu_op Activation>
void submit_moe_gate_up_vq6k(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output, uint32_t tiles, bool merged) {
    moe_gate_up_vq6k_kernel<Activation> kernel{ static_cast<const uint8_t *>(gate->data),
                                                static_cast<const uint8_t *>(up->data),
                                                static_cast<const float *>(input->data),
                                                static_cast<const int32_t *>(ids->data),
                                                static_cast<float *>(output->data),
                                                uint32_t(gate->ne[0]),
                                                uint32_t(gate->ne[1] / (merged ? 2 : 1)),
                                                uint32_t(ids->ne[0]),
                                                uint32_t(input->ne[1]),
                                                gate->nb[2],
                                                up->nb[2],
                                                input->nb[1] / sizeof(float),
                                                input->nb[2] / sizeof(float),
                                                ids->nb[1] / sizeof(int32_t),
                                                uint32_t(gate->ne[1]) };
    ctx.stream()->parallel_for(sycl::nd_range<2>({ size_t(tiles), size_t(gate->ne[1] / (merged ? 2 : 1) / 16) * 2 }, { 1, 2 }), kernel);
    GGML_SYCL_DEBUG("%s: activation=%d routes=%u\n", __func__, int(Activation), tiles);
}

template <ggml_glu_op Activation>
void submit_moe_gate_up_vq(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output, uint32_t tiles, bool merged) {
    switch (gate->type) {
        case GGML_TYPE_Q4_K:
            return submit_moe_gate_up_vq4k<Activation>(ctx, gate, up, input, ids, output, tiles, merged);
        case GGML_TYPE_Q8_0:
            return submit_moe_gate_up_vq80<Activation>(ctx, gate, up, input, ids, output, tiles, merged);
        // case GGML_TYPE_Q4_1:
        //     return submit_moe_gate_up_vq_typed<Activation, GGML_TYPE_Q4_1>(ctx, gate, up, input, ids, output, tiles);
        case GGML_TYPE_Q5_K:
            return submit_moe_gate_up_vq5k<Activation>(ctx, gate, up, input, ids, output, tiles, merged);
        case GGML_TYPE_Q6_K:
            return submit_moe_gate_up_vq6k<Activation>(ctx, gate, up, input, ids, output, tiles, merged);
        default:
            GGML_ABORT("unsupported Gate/Up type");
    }
}

constexpr uint32_t q4k_block_size  = 256;
constexpr uint32_t q4k_scale_bytes = 12;
constexpr uint32_t q4k_value_bytes = 128;

template <bool Precise = false>
bool submit_moe_gate_up_vq_q4k(sycl::queue &   q,
                               const uint8_t * up_weights,
                               const uint8_t * gate_weights,
                               const float *   input,
                               const int32_t * ids,
                               float *         output,
                               uint32_t        input_len,
                               uint32_t        output_len,
                               uint32_t        route_count,
                               size_t          up_stride,
                               size_t          gate_stride,
                               size_t          input_stride,
                               size_t          output_stride,
                               uint32_t        tokens,
                               size_t          input_token_stride,
                               size_t          ids_token_stride,
                               size_t          output_token_stride) {
    constexpr uint32_t split_k       = 2;
    constexpr uint32_t rows_per_tile = 16;
    const uint32_t     groups        = output_len / rows_per_tile;
    const size_t       elements      = size_t(input_len) * output_len;
    const size_t       blocks        = elements / q4k_block_size;

    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(tokens * route_count * groups * split_k, split_k), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const uint32_t             token          = item.get_group(0) / (route_count * groups);
            const uint32_t             route          = item.get_group(0) / groups % route_count;
            const uint32_t             output_tile    = item.get_group(0) % groups;
            const uint32_t             split_id       = item.get_local_id(0);
            const uint32_t             output_row     = output_tile * rows_per_tile;
            const uint32_t             metadata_half  = output_tile & 1;
            const uint32_t             blocks_per_row = input_len / q4k_block_size;
            const int32_t *            token_ids      = reinterpret_cast<const int32_t *>(reinterpret_cast<const uint8_t *>(ids) + token * ids_token_stride);
            const uint8_t *            expert_up      = up_weights + size_t(token_ids[route]) * up_stride;
            const uint8_t *            expert_gate    = gate_weights + size_t(token_ids[route]) * gate_stride;
            const uint8_t *            matrices[2]    = { expert_up, expert_gate };
            const float *              route_input    = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(input) + token * input_token_stride + size_t(route) * input_stride);
            float *                    route_output   = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(output) + token * output_token_stride + size_t(route) * output_stride);
            simd<float, rows_per_tile> partial[2]     = { 0.0f, 0.0f };
            slm_init(2 * split_k * rows_per_tile * sizeof(float));

#    pragma unroll
            for (uint32_t matrix = 0; matrix < 2; ++matrix) {
                const uint8_t * weight = matrices[matrix];
                const uint8_t * scales = weight + elements / 2;
                const fp16 *    d      = reinterpret_cast<const fp16 *>(scales + blocks * q4k_scale_bytes);
                const fp16 *    dmin   = d + blocks;
                for (uint32_t block = split_id; block < blocks_per_row; block += split_k) {
                    const uint32_t                                 metadata_block = output_tile / 2 * blocks_per_row + block;
                    simd<uint8_t, q4k_scale_bytes * rows_per_tile> metadata_packed;
#    pragma unroll
                    for (uint32_t byte = 0; byte < q4k_scale_bytes; ++byte) {
                        metadata_packed.template select<rows_per_tile, 1>(byte * rows_per_tile) = block_load<uint8_t, rows_per_tile>(scales + (metadata_block * q4k_scale_bytes + byte) * 32 + metadata_half * rows_per_tile);
                    }
                    const simd<fp16, rows_per_tile> metadata_d    = block_load<fp16, rows_per_tile>(d + metadata_block * 32 + metadata_half * rows_per_tile);
                    const simd<fp16, rows_per_tile> metadata_dmin = block_load<fp16, rows_per_tile>(dmin + metadata_block * 32 + metadata_half * rows_per_tile);
#    pragma unroll
                    for (uint32_t group = 0; group < 8; ++group) {
                        simd<uint32_t, rows_per_tile> weight_offsets(0, 1);
                        weight_offsets *= input_len / 2;
                        weight_offsets += output_row * blocks_per_row * q4k_value_bytes + block * q4k_value_bytes + group * 16;
                        simd<uint8_t, 256> packed_weights;
                        packed_weights.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 4, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, rows_per_tile, uint32_t>(
                            reinterpret_cast<const uint32_t *>(weight), weight_offsets);
                        simd<uint8_t, 256> shuffled_weights;
#    pragma unroll
                        for (uint32_t k = 0; k < 4; ++k) {
                            shuffled_weights.template bit_cast_view<uint16_t>().template select<16, 1>(32 * k)      = packed_weights.template bit_cast_view<uint16_t>().template select<16, 2>(32 * k);
                            shuffled_weights.template bit_cast_view<uint16_t>().template select<16, 1>(32 * k + 16) = packed_weights.template bit_cast_view<uint16_t>().template select<16, 2>(32 * k + 1);
                        }
                        simd<uint8_t, rows_per_tile> scale_codes;
                        simd<uint8_t, rows_per_tile> min_codes;
                        if (group < 4) {
                            scale_codes = metadata_packed.template select<rows_per_tile, 1>(group * rows_per_tile) & 0x3f;
                            min_codes   = metadata_packed.template select<rows_per_tile, 1>((group + 4) * rows_per_tile) & 0x3f;
                        } else {
                            scale_codes = (metadata_packed.template select<rows_per_tile, 1>((group + 4) * rows_per_tile) & 0x0f) | ((metadata_packed.template select<rows_per_tile, 1>((group - 4) * rows_per_tile) >> 6) << 4);
                            min_codes   = (metadata_packed.template select<rows_per_tile, 1>((group + 4) * rows_per_tile) >> 4) | ((metadata_packed.template select<rows_per_tile, 1>(group * rows_per_tile) >> 6) << 4);
                        }
                        // Avoid rounding scale/min separately before the MTP SwiGLU.
                        using scale_type                                   = std::conditional_t<Precise, float, fp16>;
                        const simd<scale_type, rows_per_tile> group_scales = simd<scale_type, rows_per_tile>(metadata_d) * simd<scale_type, rows_per_tile>(scale_codes);
                        const simd<scale_type, rows_per_tile> group_biases = simd<scale_type, rows_per_tile>(metadata_dmin) * simd<scale_type, rows_per_tile>(min_codes) * scale_type(-1.0f);
                        simd<fp16, 256>                       weight_low   = shuffled_weights & 0x0f;
                        simd<fp16, 256>                       weight_high  = shuffled_weights >> 4;
                        simd<scale_type, 32>                  expanded_scales;
                        simd<scale_type, 32>                  expanded_biases;
                        expanded_scales.template select<16, 2>(0) = group_scales;
                        expanded_scales.template select<16, 2>(1) = group_scales;
                        expanded_biases.template select<16, 2>(0) = group_biases;
                        expanded_biases.template select<16, 2>(1) = group_biases;
#    pragma unroll
                        for (uint32_t k = 0; k < 8; ++k) {
                            weight_low.template select<32, 1>(k * 32)  = simd<scale_type, 32>(weight_low.template select<32, 1>(k * 32)) * expanded_scales + expanded_biases;
                            weight_high.template select<32, 1>(k * 32) = simd<scale_type, 32>(weight_high.template select<32, 1>(k * 32)) * expanded_scales + expanded_biases;
                        }
                        const uint32_t            input_offset    = block * q4k_block_size + group * 32;
                        simd<fp16, rows_per_tile> activation_low  = block_load<float, rows_per_tile>(route_input + input_offset);
                        simd<fp16, rows_per_tile> activation_high = block_load<float, rows_per_tile>(route_input + input_offset + rows_per_tile);
                        partial[matrix]                           = xmx::dpas<8, 1, float, float, fp16, fp16>(partial[matrix], weight_low, activation_low);
                        partial[matrix]                           = xmx::dpas<8, 1, float, float, fp16, fp16>(partial[matrix], weight_high, activation_high);
                    }
                }
            }
            slm_block_store<float, rows_per_tile>(split_id * rows_per_tile * sizeof(float), partial[0]);
            slm_block_store<float, rows_per_tile>((split_k + split_id) * rows_per_tile * sizeof(float), partial[1]);
            barrier();
            if (split_id == 0) {
                simd<float, rows_per_tile> up = slm_block_load<float, rows_per_tile>(0);
                up += slm_block_load<float, rows_per_tile>(rows_per_tile * sizeof(float));
                simd<float, rows_per_tile> gate = slm_block_load<float, rows_per_tile>(split_k * rows_per_tile * sizeof(float));
                gate += slm_block_load<float, rows_per_tile>((split_k + 1) * rows_per_tile * sizeof(float));
                block_store<float, rows_per_tile>(route_output + output_row, gate_up_activate<rows_per_tile, GGML_GLU_OP_SWIGLU>(gate, up));
            }
        });
    });
    return true;
}

bool try_q4k_moe_decode(ggml_backend_sycl_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output) {
    if (!ptl::supports_gemv_id_swiglu_q4k(ctx, up, gate, input, ids, output)) {
        return false;
    }

    GGML_SYCL_DEBUG("%s: Q4_K Gate/Up + SwiGLU M=%lld\n", __func__, (long long) input->ne[2]);
    if (input->ne[2] > 1) {
        return submit_moe_gate_up_vq_q4k<true>(*ctx.stream(), static_cast<const uint8_t *>(up->data), static_cast<const uint8_t *>(gate->data), static_cast<const float *>(input->data), static_cast<const int32_t *>(ids->data),
                                               static_cast<float *>(output->data), 2048, 512, 8, up->nb[2], gate->nb[2], input->ne[1] == 1 ? 0 : input->nb[1], output->nb[1], input->ne[2], input->nb[2], ids->nb[1], output->nb[2]);
    }
    return submit_moe_gate_up_vq_q4k(*ctx.stream(), static_cast<const uint8_t *>(up->data), static_cast<const uint8_t *>(gate->data), static_cast<const float *>(input->data), static_cast<const int32_t *>(ids->data),
                                     static_cast<float *>(output->data), 2048, 512, 8, up->nb[2], gate->nb[2], input->ne[1] == 1 ? 0 : input->nb[1], output->nb[1], input->ne[2], input->nb[2], ids->nb[1], output->nb[2]);
}
}  // namespace

namespace ptl {
bool moe_gate_up_vq(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output, ggml_glu_op activation, bool merged) {
    if (gate->type != GGML_TYPE_Q4_K && gate->type != GGML_TYPE_Q8_0 && gate->type != GGML_TYPE_Q5_K && gate->type != GGML_TYPE_Q6_K) {
        return false;
    }
    if (!merged && gate->type == GGML_TYPE_Q4_K && activation == GGML_GLU_OP_SWIGLU && try_q4k_moe_decode(ctx, up, gate, input, ids, output)) {
        return true;
    }
    const int64_t  tokens = input->ne[2];
    const uint32_t tiles  = uint32_t(tokens * ids->ne[0]);
    if (activation == GGML_GLU_OP_GEGLU) {
        submit_moe_gate_up_vq<GGML_GLU_OP_GEGLU>(ctx, gate, up, input, ids, output, tiles, merged);
    } else {
        submit_moe_gate_up_vq<GGML_GLU_OP_SWIGLU>(ctx, gate, up, input, ids, output, tiles, merged);
    }
    return true;
}
}  // namespace ptl
#endif
