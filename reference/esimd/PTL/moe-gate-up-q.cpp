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

template <ggml_glu_op Activation> struct moe_gate_up_q4k_kernel {
    static constexpr int M      = 32;
    static constexpr int repeat = 8;
    static constexpr int slices = 4;
    const uint8_t *      gate;
    const uint8_t *      up;
    const fp16 *         packed_input;
    const int32_t *      routes;
    const int32_t *      tile_experts;
    float *              output;
    uint32_t             columns;
    uint32_t             rows;
    size_t               gate_stride;
    size_t               up_stride;
    bool                 gate_reordered;
    bool                 up_reordered;
    uint32_t             weight_rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        constexpr int grf = 256;
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<grf> };
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t tile = item.get_group(0);
        const uint32_t n    = item.get_global_id(1) * 16;
        if (n >= rows) {
            return;
        }

        simd<int32_t, M> route(tile * M, 1);
        int32_t          expert = 0;
        {
            {
                expert = tile_experts[tile];
                if (expert < 0) {
                    return;
                }
                route = block_load<int32_t, M>(routes + tile * M);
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

        const uint32_t blocks   = columns / 256;
        const size_t   elements = size_t(columns) * weight_rows;
        using scale_type        = fp16;
        for (uint32_t kb = 0; kb < blocks; ++kb) {
            const size_t meta[2] = { size_t(n / 32) * blocks + kb, size_t((n + weight_rows - rows) / 32) * blocks + kb };
            simd<uint8_t, 192>   metadata[2];
            simd<scale_type, 16> delta[2], minimum[2];
#    pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint8_t * scales = matrices[p] + elements / 2;
                const fp16 *    d      = reinterpret_cast<const fp16 *>(scales + elements / 256 * 12);
                const fp16 *    dmin   = d + elements / 256;
                {
                    simd<uint8_t, 384> full_metadata = block_load<uint8_t, 384>(scales + meta[p] * 384);
#    pragma unroll
                    for (int byte = 0; byte < 12; ++byte) {
                        metadata[p].select<16, 1>(byte * 16) = full_metadata.select<16, 1>(byte * 32 + n % 32);
                    }
                }
                delta[p]   = simd<scale_type, 16>(block_load<fp16, 16>(d + meta[p] * 32 + n % 32)) * scale_type(4);
                minimum[p] = simd<scale_type, 16>(block_load<fp16, 16>(dmin + meta[p] * 32 + n % 32)) * scale_type(-4);
            }
#    pragma unroll(1)
            for (uint32_t group = 0; group < 8; ++group) {
                simd<uint8_t, 256>   quant[2];
                simd<scale_type, 32> scales[2], biases[2];
#    pragma unroll
                for (int p = 0; p < 2; ++p) {
                    simd<uint8_t, 256> packed;
                    {
                        packed.bit_cast_view<uint32_t>() =
                            load_2d<uint32_t, 4, 16, 1, true, false>(const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(matrices[p])), columns / 2 - 1, weight_rows - 1, columns / 2 - 1, kb * 32 + group * 4, n + p * (weight_rows - rows));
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
                            a[m] = block_load<fp16, 128>(packed_input + size_t(tile) * M * columns + size_t(k) * M + m * 128);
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
            for (int m = 0; m < slices; ++m) {
                simd<float, 128> value = gate_up_activate<128, Activation>(accum[0][m], accum[1][m]);
                {
#    pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int32_t id = route[m * 8 + r];
                        if (id >= 0) {
                            block_store<float, 16>(output + size_t(id) * rows + n, value.select<16, 1>(r * 16));
                        }
                    }
                }
            }
        }
    }
};

template <ggml_glu_op Activation>
void submit_moe_gate_up_q4k(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * output, const fp16 * packed, const int32_t * routes, const int32_t * experts, uint32_t tiles, bool merged) {
    moe_gate_up_q4k_kernel<Activation> kernel{ static_cast<const uint8_t *>(gate->data),
                                               static_cast<const uint8_t *>(up->data),
                                               packed,
                                               routes,
                                               experts,
                                               static_cast<float *>(output->data),
                                               uint32_t(gate->ne[0]),
                                               uint32_t(gate->ne[1] / (merged ? 2 : 1)),
                                               gate->nb[2],
                                               up->nb[2],
                                               static_cast<const ggml_tensor_extra_gpu *>(gate->extra)->optimized_feature.reorder,
                                               static_cast<const ggml_tensor_extra_gpu *>(up->extra)->optimized_feature.reorder,
                                               uint32_t(gate->ne[1]) };
    const size_t                     output_items = size_t(gate->ne[1] / (merged ? 2 : 1) / 16);
    ctx.stream()->parallel_for(sycl::nd_range<2>({ size_t(tiles), (output_items + 31) / 32 * 32 }, { 1, 32 }), kernel);
}

// Q8_0 block layout and dequantization follow qk-gemm.cpp::gemm_q80_kernel.
template <ggml_glu_op Activation> struct moe_gate_up_q80_kernel {
    const int8_t *  gate;
    const int8_t *  up;
    const fp16 *    packed_input;
    const int32_t * routes;
    const int32_t * tile_experts;
    float *         output;
    uint32_t        columns;
    uint32_t        rows;
    size_t          gate_stride;
    size_t          up_stride;
    uint32_t        weight_rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }; }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t tile = item.get_group(0);
        const uint32_t n    = item.get_global_id(1) * 16;
        if (n >= rows) {
            return;
        }
        const int32_t expert = tile_experts[tile];
        if (expert < 0) {
            return;
        }
        simd<int32_t, 32> route       = block_load<int32_t, 32>(routes + tile * 32);
        const int8_t *    gate_data   = gate + size_t(expert) * gate_stride;
        const int8_t *    up_data     = up + size_t(expert) * up_stride;
        const size_t      elements    = size_t(columns) * weight_rows;
        const fp16 *      gate_scales = reinterpret_cast<const fp16 *>(gate_data + elements);
        const fp16 *      up_scales   = reinterpret_cast<const fp16 *>(up_data + elements);
        simd<float, 128>  gate_sum[4], up_sum[4];
#    pragma unroll
        for (int m = 0; m < 4; ++m) {
            gate_sum[m] = 0.0f;
            up_sum[m]   = 0.0f;
        }
        const uint32_t blocks = columns / 32;
        for (uint32_t k = 0; k < blocks; ++k) {
            const size_t      block      = size_t(n / 16) * blocks + k;
            const size_t      up_block   = block + size_t((weight_rows - rows) / 16) * blocks;
            simd<int8_t, 512> gate_quant = block_load<int8_t, 512>(gate_data + block * 512);
            simd<int8_t, 512> up_quant   = block_load<int8_t, 512>(up_data + up_block * 512);
            simd<fp16, 16>    gate_scale = block_load<fp16, 16>(gate_scales + block * 16) * fp16(4);
            simd<fp16, 16>    up_scale   = block_load<fp16, 16>(up_scales + up_block * 16) * fp16(4);
            simd<fp16, 32>    gate_pairs, up_pairs;
            gate_pairs.select<16, 2>(0) = gate_scale;
            gate_pairs.select<16, 2>(1) = gate_scale;
            up_pairs.select<16, 2>(0)   = up_scale;
            up_pairs.select<16, 2>(1)   = up_scale;
#    pragma unroll
            for (int half = 0; half < 2; ++half) {
                simd<fp16, 256> gate_b = gate_quant.select<256, 1>(half * 256);
                simd<fp16, 256> up_b   = up_quant.select<256, 1>(half * 256);
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    gate_b.select<32, 1>(j * 32) *= gate_pairs;
                    up_b.select<32, 1>(j * 32) *= up_pairs;
                }
                const size_t    base = size_t(tile) * 32 * columns + size_t(k * 32 + half * 16) * 32;
                simd<fp16, 128> a[4];
#    pragma unroll
                for (int m = 0; m < 4; ++m) {
                    a[m] = block_load<fp16, 128>(packed_input + base + m * 128);
                }
#    pragma unroll
                for (int m = 0; m < 4; ++m) {
                    gate_sum[m] = xmx::dpas<8, 8, float, float, fp16, fp16>(gate_sum[m], gate_b, a[m]);
                }
#    pragma unroll
                for (int m = 0; m < 4; ++m) {
                    up_sum[m] = xmx::dpas<8, 8, float, float, fp16, fp16>(up_sum[m], up_b, a[m]);
                }
            }
        }
#    pragma unroll
        for (int m = 0; m < 4; ++m) {
            simd<float, 128> value = gate_up_activate<128, Activation>(gate_sum[m], up_sum[m]);
#    pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t id = route[m * 8 + r];
                if (id >= 0) {
                    block_store<float, 16>(output + size_t(id) * rows + n, value.select<16, 1>(r * 16));
                }
            }
        }
    }
};

template <ggml_glu_op Activation>
void submit_moe_gate_up_q80(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * output, const fp16 * packed, const int32_t * routes, const int32_t * experts, uint32_t tiles, bool merged) {
    moe_gate_up_q80_kernel<Activation> kernel{ static_cast<const int8_t *>(gate->data),
                                               static_cast<const int8_t *>(up->data),
                                               packed,
                                               routes,
                                               experts,
                                               static_cast<float *>(output->data),
                                               uint32_t(gate->ne[0]),
                                               uint32_t(gate->ne[1] / (merged ? 2 : 1)),
                                               gate->nb[2],
                                               up->nb[2],
                                               uint32_t(gate->ne[1]) };
    const size_t output_items = size_t(gate->ne[1] / (merged ? 2 : 1) / 16);
    ctx.stream()->parallel_for(sycl::nd_range<2>({ size_t(tiles), (output_items + 31) / 32 * 32 }, { 1, 32 }), kernel);
    GGML_SYCL_DEBUG("%s: activation=%d tiles=%u\n", __func__, int(Activation), tiles);
}

template <ggml_glu_op Activation> struct moe_gate_up_q5k_kernel {
    const uint8_t * gate;
    const uint8_t * up;
    const fp16 *    packed_input;
    const int32_t * routes;
    const int32_t * tile_experts;
    float *         output;
    uint32_t        columns, rows;
    size_t          gate_stride, up_stride;
    uint32_t        weight_rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }; }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t tile = item.get_group(0);
        const uint32_t n    = item.get_global_id(1) * 16;
        if (n >= rows) {
            return;
        }
        const int32_t expert = tile_experts[tile];
        if (expert < 0) {
            return;
        }
        simd<int32_t, 32> route = block_load<int32_t, 32>(routes + tile * 32);
        simd<float, 128>  gate_sum[4], up_sum[4];
#    pragma unroll
        for (int m = 0; m < 4; ++m) {
            gate_sum[m] = 0;
            up_sum[m]   = 0;
        }
        for (uint32_t kb = 0; kb < columns / 256; ++kb) {
            const uint8_t *    matrices[2] = { gate + size_t(expert) * gate_stride, up + size_t(expert) * up_stride };
            const size_t       elements    = size_t(columns) * weight_rows;
            const size_t meta[2] = { size_t(n / 32) * (columns / 256) + kb, size_t((n + weight_rows - rows) / 32) * (columns / 256) + kb };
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
                delta[p]       = block_load<fp16, 16>(d + meta[p] * 32 + n % 32) * fp16(4);
                minimum[p]     = block_load<fp16, 16>(d + elements / 256 + meta[p] * 32 + n % 32) * fp16(-4);
            }
#    pragma unroll(1)
            for (uint32_t group = 0; group < 8; ++group) {
                simd<fp16, 256> gate_b[2], up_b[2];
#    pragma unroll
                for (int p = 0; p < 2; ++p) {
                    simd<uint8_t, 256> packed, quant;
                    packed.bit_cast_view<uint32_t>() = load_2d<uint32_t, 4, 16, 1, true, false>(const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(matrices[p])), columns / 2 - 1, weight_rows - 1, columns / 2 - 1, (kb * 8 + group) * 4, n + p * (weight_rows - rows));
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
                    scale.select<16, 2>(0)  = s;
                    scale.select<16, 2>(1)  = s;
                    bias.select<16, 2>(0)   = z;
                    bias.select<16, 2>(1)   = z;
                    simd<uint16_t, 64> high = block_load<uint16_t, 64>(reinterpret_cast<const uint16_t *>(matrices[p] + elements / 2) + (meta[p] * 8 + group) * 64);
#    pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        simd<uint16_t, 16> qh = high.select<16, 1>(half * 32 + n % 32);
                        simd<fp16, 256>    b;
#    pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            simd<uint16_t, 16> pair = quant.bit_cast_view<uint16_t>().select<16, 1>(j * 16);
                            pair                    = ((pair >> (half * 4)) & 0x0f0f) | (((qh >> j) & 0x0101) << 4);
                            b.select<32, 1>(j * 32) = simd<fp16, 32>(pair.bit_cast_view<uint8_t>()) * scale + bias;
                        }
                        if (p == 0) {
                            gate_b[half] = b;
                        } else {
                            up_b[half] = b;
                        }
                    }
                }
#    pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint32_t  k    = kb * 256 + group * 32 + half * 16;
                    const size_t    base = size_t(tile) * 32 * columns + size_t(k) * 32;
                    simd<fp16, 128> a[4];
#    pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        a[m] = block_load<fp16, 128>(packed_input + base + m * 128);
                    }
#    pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        gate_sum[m] = xmx::dpas<8, 8, float, float, fp16, fp16>(gate_sum[m], gate_b[half], a[m]);
                    }
#    pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        up_sum[m] = xmx::dpas<8, 8, float, float, fp16, fp16>(up_sum[m], up_b[half], a[m]);
                    }
                }
            }
        }
#    pragma unroll
        for (int m = 0; m < 4; ++m) {
            simd<float, 128> value = gate_up_activate<128, Activation>(gate_sum[m], up_sum[m]);
#    pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t id = route[m * 8 + r];
                if (id >= 0) {
                    block_store<float, 16>(output + size_t(id) * rows + n, value.select<16, 1>(r * 16));
                }
            }
        }
    }
};

template <ggml_glu_op Activation>
void submit_moe_gate_up_q5k(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * output, const fp16 * packed, const int32_t * routes, const int32_t * experts, uint32_t tiles, bool merged) {
    moe_gate_up_q5k_kernel<Activation> kernel{ static_cast<const uint8_t *>(gate->data),
                                               static_cast<const uint8_t *>(up->data),
                                               packed,
                                               routes,
                                               experts,
                                               static_cast<float *>(output->data),
                                               uint32_t(gate->ne[0]),
                                               uint32_t(gate->ne[1] / (merged ? 2 : 1)),
                                               gate->nb[2],
                                               up->nb[2],
                                               uint32_t(gate->ne[1]) };
    const size_t output_items = size_t(gate->ne[1] / (merged ? 2 : 1) / 16);
    ctx.stream()->parallel_for(sycl::nd_range<2>({ size_t(tiles), (output_items + 31) / 32 * 32 }, { 1, 32 }), kernel);
    GGML_SYCL_DEBUG("%s: activation=%d tiles=%u\n", __func__, int(Activation), tiles);
}

template <ggml_glu_op Activation> struct moe_gate_up_q6k_kernel {
    const uint8_t * gate;
    const uint8_t * up;
    const fp16 *    packed_input;
    const int32_t * routes;
    const int32_t * tile_experts;
    float *         output;
    uint32_t        columns, rows;
    size_t          gate_stride, up_stride;
    uint32_t        weight_rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }; }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t tile = item.get_group(0);
        const uint32_t n    = item.get_global_id(1) * 16;
        if (n >= rows) {
            return;
        }
        const int32_t expert = tile_experts[tile];
        if (expert < 0) {
            return;
        }
        simd<int32_t, 32> route       = block_load<int32_t, 32>(routes + tile * 32);
        const uint8_t *   matrices[2] = { gate + size_t(expert) * gate_stride, up + size_t(expert) * up_stride };
        const size_t      elements    = size_t(columns) * weight_rows;
        simd<float, 128>  accum[2][4];
#    pragma unroll
        for (int p = 0; p < 2; ++p) {
#    pragma unroll
            for (int m = 0; m < 4; ++m) {
                accum[p][m] = 0;
            }
        }
        for (uint32_t kb = 0; kb < columns / 256; ++kb) {
            const size_t meta[2] = { size_t(n / 32) * (columns / 256) + kb, size_t((n + weight_rows - rows) / 32) * (columns / 256) + kb };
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
#    pragma unroll(1)
            for (uint32_t group = 0; group < 8; ++group) {
                simd<uint8_t, 256> quant[2];
#    pragma unroll
                for (int p = 0; p < 2; ++p) {
                    simd<uint8_t, 256> packed;
                    packed.bit_cast_view<uint32_t>() = load_2d<uint32_t, 4, 16, 1, true, false>(const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(matrices[p])), columns / 2 - 1, weight_rows - 1, columns / 2 - 1, (kb * 8 + group) * 4, n + p * (weight_rows - rows));
#    pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        quant[p].bit_cast_view<uint16_t>().select<16, 1>(j * 32)      = packed.bit_cast_view<uint16_t>().select<16, 2>(j * 32);
                        quant[p].bit_cast_view<uint16_t>().select<16, 1>(j * 32 + 16) = packed.bit_cast_view<uint16_t>().select<16, 2>(j * 32 + 1);
                    }
                }
#    pragma unroll
                for (int half = 0; half < 2; ++half) {
                    simd<fp16, 256> b[2];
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
#    pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            simd<uint16_t, 16> pair    = quant[p].bit_cast_view<uint16_t>().select<16, 1>(j * 16);
                            pair                       = (((pair >> (half * 4)) << 2) & 0x3c3c) | ((qh.select<16, 1>(j / 4 * 16) << (6 - 2 * (j % 4))) & 0xc0c0);
                            b[p].select<32, 1>(j * 32) = simd<fp16, 32>(pair.bit_cast_view<int8_t>()) * scale;
                        }
                    }
                    const uint32_t  k    = kb * 256 + group * 32 + half * 16;
                    const size_t    base = size_t(tile) * 32 * columns + size_t(k) * 32;
                    simd<fp16, 128> a[4];
#    pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        a[m] = block_load<fp16, 128>(packed_input + base + m * 128);
                    }
#    pragma unroll
                    for (int p = 0; p < 2; ++p) {
#    pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            accum[p][m] = xmx::dpas<8, 8, float, float, fp16, fp16>(accum[p][m], b[p], a[m]);
                        }
                    }
                }
            }
        }
#    pragma unroll
        for (int m = 0; m < 4; ++m) {
            simd<float, 128> value = gate_up_activate<128, Activation>(accum[0][m], accum[1][m]);
#    pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t id = route[m * 8 + r];
                if (id >= 0) {
                    block_store<float, 16>(output + size_t(id) * rows + n, value.select<16, 1>(r * 16));
                }
            }
        }
    }
};

template <ggml_glu_op Activation>
void submit_moe_gate_up_q6k(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * output, const fp16 * packed, const int32_t * routes, const int32_t * experts, uint32_t tiles, bool merged) {
    moe_gate_up_q6k_kernel<Activation> kernel{ static_cast<const uint8_t *>(gate->data),
                                               static_cast<const uint8_t *>(up->data),
                                               packed,
                                               routes,
                                               experts,
                                               static_cast<float *>(output->data),
                                               uint32_t(gate->ne[0]),
                                               uint32_t(gate->ne[1] / (merged ? 2 : 1)),
                                               gate->nb[2],
                                               up->nb[2],
                                               uint32_t(gate->ne[1]) };
    const size_t output_items = size_t(gate->ne[1] / (merged ? 2 : 1) / 16);
    ctx.stream()->parallel_for(sycl::nd_range<2>({ size_t(tiles), (output_items + 31) / 32 * 32 }, { 1, 32 }), kernel);
    GGML_SYCL_DEBUG("%s: activation=%d tiles=%u\n", __func__, int(Activation), tiles);
}

template <ggml_glu_op Activation>
void submit_moe_gate_up_q(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * output, const fp16 * packed, const int32_t * routes, const int32_t * experts, uint32_t tiles, bool merged) {
    switch (gate->type) {
        case GGML_TYPE_Q4_K:
            return submit_moe_gate_up_q4k<Activation>(ctx, gate, up, output, packed, routes, experts, tiles, merged);
        case GGML_TYPE_Q8_0:
            return submit_moe_gate_up_q80<Activation>(ctx, gate, up, output, packed, routes, experts, tiles, merged);
        // case GGML_TYPE_Q4_1:
        //     return submit_moe_gate_up_q_typed<Activation, GGML_TYPE_Q4_1>(ctx, gate, up, output, packed, routes, experts, tiles);
        case GGML_TYPE_Q5_K:
            return submit_moe_gate_up_q5k<Activation>(ctx, gate, up, output, packed, routes, experts, tiles, merged);
        case GGML_TYPE_Q6_K:
            return submit_moe_gate_up_q6k<Activation>(ctx, gate, up, output, packed, routes, experts, tiles, merged);
        default:
            GGML_ABORT("unsupported Gate/Up type");
    }
}

}  // namespace

namespace ptl {
bool moe_gate_up_q(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output, ggml_glu_op activation, bool merged) {
    if (gate->type != GGML_TYPE_Q4_K && gate->type != GGML_TYPE_Q8_0 && gate->type != GGML_TYPE_Q5_K && gate->type != GGML_TYPE_Q6_K) {
        return false;
    }
    const int64_t                tokens = input->ne[2];
    const uint32_t                columns      = gate->ne[0];
    const float *                 source       = static_cast<const float *>(input->data);
    const uint32_t                topk         = ids->ne[0];
    const uint32_t                slots        = input->ne[1];
    const size_t                  slot_stride  = input->nb[1] / sizeof(float);
    const size_t                  token_stride = input->nb[2] / sizeof(float);
    ggml_sycl_pool_alloc<int32_t> route_buffer(ctx.pool());
    ggml_sycl_pool_alloc<int32_t> expert_buffer(ctx.pool());
    ggml_sycl_pool_alloc<fp16>    packed_buffer(ctx.pool());
    fp16 *                        packed          = nullptr;
    int32_t *                     routes          = nullptr;
    int32_t *                     tile_experts    = nullptr;
    uint32_t                      tiles           = 0;
    constexpr uint32_t            tile_rows       = 32;
    const uint32_t                experts         = gate->ne[2];
    const uint32_t                count           = tokens * topk;
    tiles                                         = (count + (tile_rows - 1) * experts + tile_rows - 1) / tile_rows;
    const uint32_t capacity                       = tiles * tile_rows;
    route_buffer.alloc(capacity);
    expert_buffer.alloc(tiles);
    routes       = route_buffer.get();
    tile_experts = expert_buffer.get();
    const int32_t * selected  = static_cast<const int32_t *>(ids->data);
    const size_t    id_stride = ids->nb[1] / sizeof(int32_t);
    ctx.stream()->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> counts(sycl::range<1>(experts), cgh);
        sycl::local_accessor<int32_t, 1> offsets(sycl::range<1>(experts), cgh);
        cgh.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> item) {
            const uint32_t lane = item.get_local_id(0);
            for (uint32_t i = lane; i < capacity; i += 256) {
                routes[i] = -1;
            }
            for (uint32_t i = lane; i < tiles; i += 256) {
                tile_experts[i] = -1;
            }
            for (uint32_t e = lane; e < experts; e += 256) {
                counts[e] = 0;
            }
            item.barrier();
            for (uint32_t i = lane; i < count; i += 256) {
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(counts[selected[(i / topk) * id_stride + i % topk]]).fetch_add(1);
            }
            item.barrier();
            if (lane == 0) {
                int32_t offset = 0;
                for (uint32_t e = 0; e < experts; ++e) {
                    offsets[e] = offset;
                    offset += (counts[e] + tile_rows - 1) / tile_rows * tile_rows;
                }
            }
            item.barrier();
            for (uint32_t e = lane; e < experts; e += 256) {
                for (int32_t i = 0; i < counts[e]; i += tile_rows) {
                    tile_experts[(offsets[e] + i) / tile_rows] = e;
                }
            }
            item.barrier();
            for (uint32_t i = lane; i < count; i += 256) {
                const int32_t position = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(offsets[selected[(i / topk) * id_stride + i % topk]]).fetch_add(1);
                routes[position]       = i;
            }
        });
    });
    packed_buffer.alloc(size_t(capacity) * columns);
    packed = packed_buffer.get();
    ctx.stream()->parallel_for(sycl::nd_range<2>({ 32 * ((columns + 4095) / 4096), capacity / 16 }, { 32, 1 }), gate_up_input_kernel<32, true>{ source, routes, packed, columns, uint32_t(tokens), topk, slots, slot_stride, token_stride });
    if (activation == GGML_GLU_OP_GEGLU) {
        submit_moe_gate_up_q<GGML_GLU_OP_GEGLU>(ctx, gate, up, output, packed, routes, tile_experts, tiles, merged);
    } else {
        submit_moe_gate_up_q<GGML_GLU_OP_SWIGLU>(ctx, gate, up, output, packed, routes, tile_experts, tiles, merged);
    }

    return true;
}
}  // namespace ptl
#endif
