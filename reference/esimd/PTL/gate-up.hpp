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
#pragma once

#include "../../common.hpp"

struct ggml_backend_graph_optimize_params;

#ifdef GGML_SYCL_GATE_UP_FUSION
#    include <sycl/ext/intel/esimd.hpp>
#endif

namespace ptl {

int ffn_gate_up(ggml_backend_sycl_context & ctx, ggml_cgraph * graph, int index, ggml_backend_graph_optimize_params * params = nullptr);
int moe_gate_up(ggml_backend_sycl_context & ctx, ggml_cgraph * graph, int index, ggml_backend_graph_optimize_params * params = nullptr);

bool gate_up(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output, ggml_glu_op activation, bool merged = false, bool check_data = true);

bool ffn_gate_up_vq(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, ggml_tensor * output, ggml_glu_op activation);
bool ffn_gate_up_q(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, ggml_tensor * output, ggml_glu_op activation);
bool moe_gate_up_vq(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output, ggml_glu_op activation, bool merged = false);
bool moe_gate_up_q(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output, ggml_glu_op activation, bool merged = false);

#ifdef GGML_SYCL_GATE_UP_FUSION
template <int N, ggml_glu_op Activation> ESIMD_INLINE SYCL_ESIMD_FUNCTION sycl::ext::intel::esimd::simd<float, N> gate_up_activate(sycl::ext::intel::esimd::simd<float, N> gate, sycl::ext::intel::esimd::simd<float, N> up) {
    using namespace sycl::ext::intel::esimd;
    static_assert(Activation == GGML_GLU_OP_GEGLU || Activation == GGML_GLU_OP_SWIGLU);
    if constexpr (Activation == GGML_GLU_OP_GEGLU) {
        simd<float, N> t = 0.7978845608028654f * gate * (1.0f + 0.044715f * gate * gate);
        return gate / (1.0f + exp(-2.0f * t)) * up;
    } else {
        return gate / (1.0f + exp(-gate)) * up;
    }
}

template <int N> ESIMD_INLINE SYCL_ESIMD_FUNCTION sycl::ext::intel::esimd::simd<float, N> gate_up_activate(sycl::ext::intel::esimd::simd<float, N> gate, sycl::ext::intel::esimd::simd<float, N> up, ggml_glu_op activation) {
    if (activation == GGML_GLU_OP_SWIGLU) {
        return gate_up_activate<N, GGML_GLU_OP_SWIGLU>(gate, up);
    }
    return gate_up_activate<N, GGML_GLU_OP_GEGLU>(gate, up);
}

// Vectorized packing from qk-gemm.cpp::shuffle_input, with an optional route map.
template <int TileRows, bool Routed> struct gate_up_input_kernel {
    const float *   input;
    const int32_t * routes;
    sycl::half *    output;
    uint32_t        columns;
    uint32_t        tokens;
    uint32_t        topk;
    uint32_t        slots;
    size_t          slot_stride;
    size_t          token_stride;

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        static_assert(TileRows % 16 == 0);
        constexpr uint32_t block_width = 4096;
        const uint32_t     h           = item.get_group(0);
        const uint32_t     v           = item.get_group(1);
        const uint32_t     local_range = item.get_local_range(0);
        const uint32_t     local_id    = item.get_local_linear_id();
        const uint32_t     tile        = v * 16 / TileRows;
        const uint32_t     row_inner   = v * 16 % TileRows;
        simd<int32_t, 16>  row_ids;
        if constexpr (Routed) {
            if (routes[tile * TileRows] < 0) {
                return;
            }
            row_ids = block_load<int32_t, 16>(routes + v * 16);
        }
#    pragma unroll
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const uint32_t k_offset = h * block_width + (local_id + pass * local_range) * 64;
            if (k_offset >= columns) {
                continue;
            }
            simd<float, 1024>      input_data  = 0;
            simd<sycl::half, 1024> output_data = 0;
#    pragma unroll
            for (uint32_t row = 0; row < 16; ++row) {
                if constexpr (Routed) {
                    if (row_ids[row] >= 0) {
                        const uint32_t id                  = row_ids[row];
                        input_data.select<64, 1>(row * 64) = block_load<float, 64>(input + size_t(id / topk) * token_stride + (id % topk % slots) * slot_stride + k_offset);
                    }
                } else {
                    if (v * 16 + row < tokens) {
                        input_data.select<64, 1>(row * 64) = block_load<float, 64>(input + size_t(v * 16 + row) * token_stride + k_offset);
                    }
                }
            }
#    pragma unroll
            for (uint32_t row = 0; row < 16; ++row) {
#    pragma unroll
                for (uint32_t k = 0; k < 4; ++k) {
                    output_data.select<16, 1>(k * 256 + row * 16) = input_data.select<16, 1>(row * 64 + k * 16) * 0.25f;
                }
            }
            size_t offset = size_t(tile) * TileRows * columns + size_t(k_offset) * TileRows + row_inner * 16;
#    pragma unroll
            for (uint32_t k = 0; k < 4; ++k) {
                block_store<sycl::half, 256>(output + offset, output_data.select<256, 1>(k * 256));
                offset += 16 * TileRows;
            }
        }
    }
};
#endif

}  // namespace ptl
