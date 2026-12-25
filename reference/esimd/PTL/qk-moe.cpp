#include "qk-gemm.hpp"
#include "qk-moe.hpp"

#include <limits>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace {

using namespace sycl::ext::intel::esimd;
using fp16 = sycl::half;

constexpr uint32_t tile_rows = 32;

struct moe_input_kernel {
    const float *   input;
    const int32_t * routes;
    fp16 *          packed;
    uint32_t        columns;
    uint32_t        topk;
    uint32_t        slots;
    size_t          slot_stride;
    size_t          token_stride;

    void operator()(sycl::id<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t           tile = item[0];
        const uint32_t           k    = item[1] * 16;
        simd<int32_t, tile_rows> ids  = block_load<int32_t, tile_rows>(routes + tile * tile_rows);
        if (ids[0] < 0) {
            return;
        }
        simd<fp16, tile_rows * 16> values = 0;
#pragma unroll
        for (uint32_t m = 0; m < tile_rows; ++m) {
            if (ids[m] >= 0) {
                const uint32_t route         = ids[m];
                values.select<16, 1>(m * 16) = block_load<float, 16>(input + size_t(route / topk) * token_stride + (route % topk % slots) * slot_stride + k) * 0.25f;
            }
        }
        block_store<fp16, tile_rows * 16>(packed + size_t(tile) * tile_rows * columns + k * tile_rows, values);
    }
};

template <bool Q5, bool DirectInput> struct moe_gemm_kernel {
    const uint8_t * weights;
    const fp16 *    input;
    const int32_t * routes;
    const int32_t * experts;
    float *         output;
    uint32_t        columns;
    uint32_t        rows;
    uint32_t        topk;
    size_t          expert_stride;
    size_t          slot_stride;
    size_t          token_stride;
    uint32_t        input_slots;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }; }

    void operator()(sycl::id<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t tile   = item[0];
        const uint32_t n      = item[1] * 32;
        const int32_t  expert = experts[tile];
        if (expert < 0) {
            return;
        }
        const uint8_t *           low      = weights + size_t(expert) * expert_stride;
        const size_t              elements = size_t(columns) * rows;
        const uint8_t *           high     = low + elements / 2;
        const uint8_t *           scales   = high + (Q5 ? elements / 8 : 0);
        const fp16 *              d        = reinterpret_cast<const fp16 *>(scales + elements / 256 * 12);
        const fp16 *              dmin     = d + elements / 256;
        simd<int32_t, tile_rows>  ids      = block_load<int32_t, tile_rows>(routes + tile * tile_rows);
        simd<uint32_t, tile_rows> input_offsets;
        if constexpr (DirectInput) {
            // Gate/up broadcasts a token; down has one activation row per route.
            simd<uint32_t, tile_rows> valid_ids = max<int32_t>(ids, 0);
            input_offsets                       = ((valid_ids / topk) * input_slots + valid_ids % topk % input_slots) * columns * sizeof(fp16);
        }
        simd<float, 128> accum[2][tile_rows / 8];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int m = 0; m < tile_rows / 8; ++m) {
                accum[g][m] = 0;
            }
        }
        for (uint32_t kb = 0; kb < columns / 256; ++kb) {
            const size_t       meta     = size_t(n / 32) * (columns / 256) + kb;
            simd<uint8_t, 384> metadata = block_load<uint8_t, 384>(scales + meta * 384);
            simd<fp16, 32>     delta    = block_load<fp16, 32>(d + meta * 32) * fp16(4);
            simd<fp16, 32>     minimum  = block_load<fp16, 32>(dmin + meta * 32) * fp16(-4);
            for (uint32_t group = 0; group < 8; ++group) {
                const uint32_t    k = kb * 256 + group * 32;
                simd<uint8_t, 32> sc, mn;
                if (group < 4) {
                    sc = metadata.select<32, 1>(group * 32) & 63;
                    mn = metadata.select<32, 1>((group + 4) * 32) & 63;
                } else {
                    sc = (metadata.select<32, 1>((group + 4) * 32) & 15) | ((metadata.select<32, 1>((group - 4) * 32) >> 6) << 4);
                    mn = (metadata.select<32, 1>((group + 4) * 32) >> 4) | ((metadata.select<32, 1>(group * 32) >> 6) << 4);
                }
                simd<fp16, 32>     scale = delta * simd<fp16, 32>(sc);
                simd<fp16, 32>     zero  = minimum * simd<fp16, 32>(mn);
                simd<uint8_t, 512> packed;
                packed.bit_cast_view<uint32_t>() = load_2d<uint32_t, 4, 32, 1, true, false>(const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(low)), columns / 2 - 1, rows - 1, columns / 2 - 1, k / 8, n);
                simd<uint8_t, 256> quant[2];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        quant[g].template bit_cast_view<uint16_t>().template select<16, 1>(j * 32)      = packed.bit_cast_view<uint16_t>().select<16, 2>(j * 64 + g * 32);
                        quant[g].template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = packed.bit_cast_view<uint16_t>().select<16, 2>(j * 64 + g * 32 + 1);
                    }
                }
                simd<uint16_t, 64> qh;
                if constexpr (Q5) {
                    qh = block_load<uint16_t, 64>(reinterpret_cast<const uint16_t *>(high + (meta * 8 + group) * 128));
                }
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    simd<fp16, 256> b[2];
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        simd<fp16, 32> s, z;
                        s.select<16, 2>(0) = scale.select<16, 1>(g * 16);
                        s.select<16, 2>(1) = scale.select<16, 1>(g * 16);
                        z.select<16, 2>(0) = zero.select<16, 1>(g * 16);
                        z.select<16, 2>(1) = zero.select<16, 1>(g * 16);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            simd<uint16_t, 16> pair = (quant[g].template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) >> (half * 4)) & 0x0f0f;
                            if constexpr (Q5) {
                                simd<uint16_t, 16> bits = qh.select<16, 1>(half * 32 + g * 16);
                                if (j < 4) {
                                    pair |= (bits << (4 - j)) & 0x1010;
                                } else {
                                    pair |= (bits >> (j - 4)) & 0x1010;
                                }
                            }
                            simd<fp16, 32> values               = pair.bit_cast_view<uint8_t>().read();
                            b[g].template select<32, 1>(j * 32) = values * s + z;
                        }
                    }
#pragma unroll
                    for (int m = 0; m < tile_rows / 8; ++m) {
                        simd<fp16, 128> av;
                        if constexpr (DirectInput) {
                            namespace ex               = sycl::ext::intel::experimental::esimd;
                            simd<uint32_t, 8>  offsets = input_offsets.select<8, 1>(m * 8).read() + (k + half * 16) * sizeof(fp16);
                            simd<uint32_t, 64> loaded  = ex::lsc_gather<uint32_t, 8, ex::lsc_data_size::u32, ex::cache_hint::cached, ex::cache_hint::cached, 8, uint32_t>(reinterpret_cast<const uint32_t *>(input), offsets);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                av.bit_cast_view<uint32_t>().select<8, 1>(r * 8) = loaded.select<8, 8>(r);
                            }
                        } else {
                            av = block_load<fp16, 128>(input + size_t(tile) * tile_rows * columns + (k + half * 16) * tile_rows + m * 128);
                        }
#pragma unroll
                        for (int g = 0; g < 2; ++g) {
                            accum[g][m] = xmx::dpas<8, 8, float, float, fp16, fp16>(accum[g][m], b[g], av);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < tile_rows / 8; ++m) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t route = ids[m * 8 + r];
                if (route >= 0) {
                    float * dst = output + size_t(route / topk) * token_stride + (route % topk) * slot_stride + n;
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        block_store<float, 16>(dst + g * 16, accum[g][m].template select<16, 1>(r * 16));
                    }
                }
            }
        }
    }
};

}  // namespace

namespace ptl {

bool moe(ggml_backend_sycl_context & ctx, const ggml_tensor * weights, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output) {
    const gpu_arch arch  = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    const auto *   extra = static_cast<const ggml_tensor_extra_gpu *>(weights->extra);
    const bool     q51   = weights->type == GGML_TYPE_Q5_1;
    if ((arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u) || (weights->type != GGML_TYPE_Q4_K && weights->type != GGML_TYPE_Q5_K && !q51) || (!q51 && (!extra || !extra->optimized_feature.ops_ptl)) ||
        !ggml_is_contiguous(weights) || weights->ne[3] != 1 || weights->ne[0] % (q51 ? 32 : 256) != 0 || weights->ne[1] % 128 != 0 || weights->ne[2] < 1 || weights->ne[2] > 256 || input->type != GGML_TYPE_F32 ||
        output->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0 || ids->ne[2] != 1 || ids->ne[3] != 1 || input->ne[2] <= 1 || input->ne[3] != 1 ||
        input->ne[0] != weights->ne[0] || input->ne[2] != ids->ne[1] || ids->ne[0] < 1 || ids->ne[0] > weights->ne[2] || (input->ne[1] != 1 && input->ne[1] != ids->ne[0]) || input->nb[0] != sizeof(float) || output->nb[0] != sizeof(float) ||
        output->ne[0] != weights->ne[1] || output->ne[1] != ids->ne[0] || output->ne[2] != ids->ne[1] || output->ne[3] != 1 || weights->ne[0] > UINT32_MAX || weights->ne[1] > UINT32_MAX || input->nb[1] % sizeof(float) != 0 ||
        input->nb[2] % sizeof(float) != 0 || output->nb[1] % sizeof(float) != 0 || output->nb[2] % sizeof(float) != 0 || ids->ne[1] > (INT32_MAX - (tile_rows - 1) * weights->ne[2] - tile_rows) / ids->ne[0]) {
        return false;
    }
    if (q51 && (weights->ne[0] != 704 || weights->ne[1] != 2816 || weights->ne[2] != 128 || ids->ne[0] != 8 || input->ne[1] != 8 || (input->ne[2] != 1024 && input->ne[2] != 2048) || (extra && extra->optimized_feature.reorder) ||
                ggml_get_op_params_i32(output, 3) != GGML_PREC_DEFAULT || !ggml_is_contiguous(input) || !ggml_is_contiguous(output) || !weights->data || !input->data || !ids->data || !output->data ||
                reinterpret_cast<uintptr_t>(weights->data) % 64 || ids->nb[1] < 8 * sizeof(int32_t) || reinterpret_cast<uintptr_t>(ids->data) % alignof(int32_t) || reinterpret_cast<uintptr_t>(input->data) % 16 ||
                reinterpret_cast<uintptr_t>(output->data) % 16 || !ctx.stream()->has_property<sycl::property::queue::in_order>() || !ctx.stream()->get_device().has(sycl::aspect::ext_intel_matrix))) {
        return false;
    }
    const uint32_t                experts      = weights->ne[2];
    const uint32_t                topk         = ids->ne[0];
    const size_t                  id_stride    = ids->nb[1] / sizeof(int32_t);
    const uint32_t                count        = topk * ids->ne[1];
    const uint32_t                tiles        = (count + (tile_rows - 1) * experts + tile_rows - 1) / tile_rows;
    const uint32_t                capacity     = tiles * tile_rows;
    const uint32_t                columns      = weights->ne[0];
    const uint32_t                rows         = weights->ne[1];
    const bool                    direct_input = input->ne[1] == 1 && uint64_t(ggml_nelements(input)) * sizeof(fp16) <= UINT32_MAX;
    auto *                        stream       = ctx.stream();
    ggml_sycl_pool_alloc<int32_t> route_buffer(ctx.pool(), capacity);
    ggml_sycl_pool_alloc<int32_t> expert_buffer(ctx.pool(), tiles);
    ggml_sycl_pool_alloc<fp16>    input_buffer(ctx.pool(), direct_input ? ggml_nelements(input) : size_t(capacity) * columns);
    int32_t *                     routes       = route_buffer.get();
    int32_t *                     tile_experts = expert_buffer.get();
    const int32_t *               selected     = static_cast<const int32_t *>(ids->data);
    stream->submit([&](sycl::handler & cgh) {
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
            if (lane < experts) {
                counts[lane] = 0;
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
            if (lane < experts) {
                for (int32_t i = 0; i < counts[lane]; i += tile_rows) {
                    tile_experts[(offsets[lane] + i) / tile_rows] = lane;
                }
            }
            item.barrier();
            for (uint32_t i = lane; i < count; i += 256) {
                const int32_t pos = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(offsets[selected[(i / topk) * id_stride + i % topk]]).fetch_add(1);
                routes[pos]       = i;
            }
        });
    });
    if (direct_input) {
        const float * source       = static_cast<const float *>(input->data);
        fp16 *        packed_input = input_buffer.get();
        const size_t  slots        = input->ne[1];
        const size_t  slot_stride  = input->nb[1] / sizeof(float);
        const size_t  token_stride = input->nb[2] / sizeof(float);
        stream->parallel_for(sycl::range<1>(ggml_nelements(input)), [=](sycl::id<1> item) {
            const size_t i  = item[0];
            packed_input[i] = fp16(source[(i / columns / slots) * token_stride + (i / columns % slots) * slot_stride + i % columns] * 0.25f);
        });
    } else {
        stream->parallel_for(sycl::range<2>(tiles, columns / 16),
                             moe_input_kernel{ static_cast<const float *>(input->data), routes, input_buffer.get(), columns, topk, uint32_t(input->ne[1]), input->nb[1] / sizeof(float), input->nb[2] / sizeof(float) });
    }
    if (q51) {
        gemm_id_q51(ctx, weights, input_buffer.get(), routes, tile_experts, output, tiles);
    } else if (weights->type == GGML_TYPE_Q4_K) {
        if (direct_input) {
            stream->parallel_for(sycl::range<2>(tiles, rows / 32), moe_gemm_kernel<false, true>{ static_cast<const uint8_t *>(weights->data), input_buffer.get(), routes, tile_experts, static_cast<float *>(output->data), columns, rows, topk,
                                                                                                 weights->nb[2], output->nb[1] / sizeof(float), output->nb[2] / sizeof(float), uint32_t(input->ne[1]) });
        } else {
            stream->parallel_for(sycl::range<2>(tiles, rows / 32), moe_gemm_kernel<false, false>{ static_cast<const uint8_t *>(weights->data), input_buffer.get(), routes, tile_experts, static_cast<float *>(output->data), columns, rows,
                                                                                                  topk, weights->nb[2], output->nb[1] / sizeof(float), output->nb[2] / sizeof(float), uint32_t(input->ne[1]) });
        }
    } else {
        if (direct_input) {
            stream->parallel_for(sycl::range<2>(tiles, rows / 32), moe_gemm_kernel<true, true>{ static_cast<const uint8_t *>(weights->data), input_buffer.get(), routes, tile_experts, static_cast<float *>(output->data), columns, rows, topk,
                                                                                                weights->nb[2], output->nb[1] / sizeof(float), output->nb[2] / sizeof(float), uint32_t(input->ne[1]) });
        } else {
            stream->parallel_for(sycl::range<2>(tiles, rows / 32), moe_gemm_kernel<true, false>{ static_cast<const uint8_t *>(weights->data), input_buffer.get(), routes, tile_experts, static_cast<float *>(output->data), columns, rows, topk,
                                                                                                 weights->nb[2], output->nb[1] / sizeof(float), output->nb[2] / sizeof(float), uint32_t(input->ne[1]) });
        }
    }
    return true;
}

}  // namespace ptl
