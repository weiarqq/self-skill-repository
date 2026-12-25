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
#include "qk-gemm.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

using namespace std;
using namespace sycl::ext::intel::esimd;
using fp16 = sycl::half;

#define Q5K_GEMV_PAIR_WIDE_QS     1
#define Q5K_GEMV_PAIR_META_GATHER 1

#define Q5K_GEMV_PAIR_FUSED_INPUT 1

#define Q5K_GEMV_PAIR_REDUCE4 1

#define Q6K_GEMV_PAIR_WIDE_QS     1
#define Q6K_GEMV_PAIR_META_GATHER 1

#define Q6K_GEMV_PAIR_QH_GATHER   1
#define Q6K_GEMV_PAIR_FUSED_INPUT 1
#define Q6K_GEMV_PAIR_REDUCE4     1

namespace {

using namespace sycl;
using namespace sycl::ext::intel::esimd;
using fp16 = sycl::half;

constexpr uint32_t q4k_block_size          = 256;
constexpr uint32_t q4k_scale_bytes         = 12;
constexpr uint32_t q6k_block_size          = 256;
constexpr uint32_t q41_block_size          = 32;
constexpr uint32_t q41_value_bytes         = 16;
constexpr uint32_t q5k_value_bytes         = 128;
constexpr uint32_t q5k_block_size          = 256;
constexpr uint32_t q5k_scale_bytes         = 12;
constexpr uint32_t q4k_value_bytes         = 128;
constexpr uint32_t q4k_xmx_max_local_range = 64;
constexpr uint32_t q4k_aos_slice_rows      = 32768;

template <int Rows, typename Input = fp16, int SplitK = 1> struct gemm_q80_kernel {
    const Input *  inputs;
    const int8_t * weights;
    const fp16 *   scales;
    float *        outputs;
    uint32_t       tokens;
    uint32_t       columns;
    uint32_t       rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        constexpr int grf = Rows <= 16 ? 128 : 256;
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<grf> };
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t   output = item.get_global_id(0) * 16;
        const uint32_t   token  = item.get_global_id(1) / SplitK * Rows;
        const uint32_t   split  = item.get_global_id(1) % SplitK;
        simd<float, 128> accum[Rows / 8];
#pragma unroll
        for (int t = 0; t < Rows / 8; ++t) {
            accum[t] = 0;
        }
        for (uint32_t k = split; k < columns / 32; k += SplitK) {
            simd<fp16, 256> low, high;
            const size_t     block  = size_t(output / 16) * (columns / 32) + k;
            simd<int8_t, 512> packed = block_load<int8_t, 512>(weights + block * 512);
            simd<fp16, 16>    scale  = block_load<fp16, 16>(scales + block * 16) * fp16(4.0f);
            simd<fp16, 32>    pairs;
            pairs.select<16, 2>(0) = scale;
            pairs.select<16, 2>(1) = scale;
            low                    = packed.select<256, 1>(0);
            high                   = packed.select<256, 1>(256);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                low.select<32, 1>(i * 32) *= pairs;
                high.select<32, 1>(i * 32) *= pairs;
            }
#pragma unroll
            for (int t = 0; t < Rows / 8; ++t) {
                auto raw0 = load_2d<Input, 16, 8>(const_cast<Input *>(inputs), columns * sizeof(Input) - 1, tokens - 1, columns * sizeof(Input) - 1, k * 32, token + t * 8);
                auto raw1 = load_2d<Input, 16, 8>(const_cast<Input *>(inputs), columns * sizeof(Input) - 1, tokens - 1, columns * sizeof(Input) - 1, k * 32 + 16, token + t * 8);
                if constexpr (sizeof(Input) == sizeof(float)) {
                    raw0 *= 0.25f;
                    raw1 *= 0.25f;
                }
                simd<fp16, 128> a0 = raw0;
                simd<fp16, 128> a1 = raw1;
                accum[t]           = xmx::dpas<8, 8, float, float, fp16, fp16>(accum[t], low, a0);
                accum[t]           = xmx::dpas<8, 8, float, float, fp16, fp16>(accum[t], high, a1);
            }
        }
#pragma unroll
        for (int t = 0; t < Rows / 8; ++t) {
            store_2d<float, 16, 8>(outputs + size_t(split) * tokens * rows, rows * sizeof(float) - 1, tokens - 1, rows * sizeof(float) - 1, output, token + t * 8, accum[t]);
        }
    }
};

template <int Rows, int Groups, typename Input = fp16> struct gemm_q80_block_kernel {
    static_assert(Rows % 8 == 0 && 256 % Rows == 0, "Q8_0 tiles must divide the packed token block");
    const Input *  inputs;
    const int8_t * weights;
    const fp16 *   scales;
    float *        outputs;
    uint32_t       tokens;
    uint32_t       columns;
    uint32_t       rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> }; }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t   output = item.get_global_id(0) * Groups * 16;
        const uint32_t   token  = item.get_global_id(1) * Rows;
        simd<float, 128> accum[Groups][Rows / 8];
#pragma unroll
        for (int n = 0; n < Groups; ++n) {
#pragma unroll
            for (int m = 0; m < Rows / 8; ++m) {
                accum[n][m] = 0;
            }
        }
        simd<fp16, 256> low[Groups], high[Groups];
#pragma unroll
        for (int n = 0; n < Groups; ++n) {
            const size_t      block  = size_t(output / 16 + n) * (columns / 32);
            simd<int8_t, 512> packed = block_load<int8_t, 512>(weights + block * 512);
            simd<fp16, 16>    scale  = block_load<fp16, 16>(scales + block * 16) * fp16(4.0f);
            simd<fp16, 32>    pairs;
            pairs.select<16, 2>(0) = scale;
            pairs.select<16, 2>(1) = scale;
            low[n]                 = packed.select<256, 1>(0);
            high[n]                = packed.select<256, 1>(256);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                low[n].template select<32, 1>(i * 32) *= pairs;
                high[n].template select<32, 1>(i * 32) *= pairs;
            }
        }
        for (uint32_t k = 0; k < columns / 32; ++k) {
            // Load the next quantized block before consuming the current DPAS operands.
            simd<int8_t, 512> packed_next[Groups];
            simd<fp16, 16>    scale_next[Groups];
            if (k + 1 < columns / 32) {
#pragma unroll
                for (int n = 0; n < Groups; ++n) {
                    const size_t block = size_t(output / 16 + n) * (columns / 32) + k + 1;
                    packed_next[n]     = block_load<int8_t, 512>(weights + block * 512);
                    scale_next[n]      = block_load<fp16, 16>(scales + block * 16);
                }
            }
            // Match shuffle_input's [M256][K16][M-inner][K-inner] layout.
            const size_t base = size_t(token / 256) * 256 * columns + size_t(k) * 32 * 256 + token % 256 * 16;
#pragma unroll
            for (int m = 0; m < Rows / 8; ++m) {
                simd<fp16, 128> a0, a1;
                if constexpr (sizeof(Input) == sizeof(float)) {
                    a0 = load_2d<float, 16, 8>(const_cast<float *>(inputs), columns * sizeof(float) - 1, tokens - 1, columns * sizeof(float) - 1, k * 32, token + m * 8) * 0.25f;
                    a1 = load_2d<float, 16, 8>(const_cast<float *>(inputs), columns * sizeof(float) - 1, tokens - 1, columns * sizeof(float) - 1, k * 32 + 16, token + m * 8) * 0.25f;
                } else {
                    a0 = block_load<fp16, 128>(inputs + base + m * 128);
                    a1 = block_load<fp16, 128>(inputs + base + 16 * 256 + m * 128);
                }
#pragma unroll
                for (int n = 0; n < Groups; ++n) {
                    accum[n][m] = xmx::dpas<8, 8, float, float, fp16, fp16>(accum[n][m], low[n], a0);
                    accum[n][m] = xmx::dpas<8, 8, float, float, fp16, fp16>(accum[n][m], high[n], a1);
                }
            }
            if (k + 1 < columns / 32) {
#pragma unroll
                for (int n = 0; n < Groups; ++n) {
                    simd<fp16, 16> scale = scale_next[n] * fp16(4.0f);
                    simd<fp16, 32> pairs;
                    pairs.select<16, 2>(0) = scale;
                    pairs.select<16, 2>(1) = scale;
                    low[n]                 = packed_next[n].template select<256, 1>(0);
                    high[n]                = packed_next[n].template select<256, 1>(256);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        low[n].template select<32, 1>(i * 32) *= pairs;
                        high[n].template select<32, 1>(i * 32) *= pairs;
                    }
                }
            }
        }
#pragma unroll
        for (int n = 0; n < Groups; ++n) {
#pragma unroll
            for (int m = 0; m < Rows / 8; ++m) {
                store_2d<float, 16, 8>(outputs, rows * sizeof(float) - 1, tokens - 1, rows * sizeof(float) - 1, output + n * 16, token + m * 8, accum[n][m]);
            }
        }
    }
};

struct gemm_q80_q41_pipeline_kernel {
    const fp16 * inputs;
    const int8_t * weights;
    const fp16 * scales;
    float * outputs;
    uint32_t tokens;
    uint32_t columns;
    uint32_t rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t h = item.get_group(0);
        const uint32_t v = item.get_group(1);
        const uint32_t hh = item.get_local_linear_id() & 7;
        const uint32_t vv = item.get_local_linear_id() >> 3;
        const uint32_t token = v * 256 + vv * 64;
        const uint32_t output = h * 256 + hh * 32;
        if (token >= tokens) {
            return;
        }
        const uint32_t blocks = columns / 32;
        const size_t b0 = size_t(output / 16) * blocks;
        const size_t b1 = b0 + blocks;
        size_t a_offset = size_t(v) * 256 * columns + vv * 64 * 16;
        simd<fp16, 32> scales_buf;
        simd<int8_t, 256> BData0, BData1;
        simd<fp16, 256> BData0_tik, BData1_tik, BData0_tok, BData1_tok;
#define Q80_Q41_A_DECLARE(S) \
        simd<fp16, 128> AData0_##S, AData1_##S, AData2_##S, AData3_##S, AData4_##S, AData5_##S, AData6_##S, AData7_##S
        Q80_Q41_A_DECLARE(tik);
        Q80_Q41_A_DECLARE(tok);
        simd<float, 128> CData00 = 0, CData10 = 0, CData20 = 0, CData30 = 0, CData40 = 0, CData50 = 0, CData60 = 0, CData70 = 0;
        simd<float, 128> CData01 = 0, CData11 = 0, CData21 = 0, CData31 = 0, CData41 = 0, CData51 = 0, CData61 = 0, CData71 = 0;
#define Q80_Q41_A_LOAD(S) \
        AData0_##S = block_load<fp16, 128>(inputs + a_offset + 128 * 0); \
        AData1_##S = block_load<fp16, 128>(inputs + a_offset + 128 * 1); \
        AData2_##S = block_load<fp16, 128>(inputs + a_offset + 128 * 2); \
        AData3_##S = block_load<fp16, 128>(inputs + a_offset + 128 * 3); \
        AData4_##S = block_load<fp16, 128>(inputs + a_offset + 128 * 4); \
        AData5_##S = block_load<fp16, 128>(inputs + a_offset + 128 * 5); \
        AData6_##S = block_load<fp16, 128>(inputs + a_offset + 128 * 6); \
        AData7_##S = block_load<fp16, 128>(inputs + a_offset + 128 * 7)
#define Q80_Q41_DPAS(S) \
        CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_##S, AData0_##S); \
        CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_##S, AData1_##S); \
        CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_##S, AData2_##S); \
        CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_##S, AData3_##S); \
        CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_##S, AData4_##S); \
        CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_##S, AData5_##S); \
        CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_##S, AData6_##S); \
        CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_##S, AData7_##S); \
        CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_##S, AData0_##S); \
        CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_##S, AData1_##S); \
        CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_##S, AData2_##S); \
        CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_##S, AData3_##S); \
        CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_##S, AData4_##S); \
        CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_##S, AData5_##S); \
        CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_##S, AData6_##S); \
        CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_##S, AData7_##S)

        Q80_Q41_A_LOAD(tik);
        scales_buf.select<16, 1>(0) = block_load<fp16, 16>(scales + b0 * 16) * fp16(4);
        scales_buf.select<16, 1>(16) = block_load<fp16, 16>(scales + b1 * 16) * fp16(4);
        {
            simd<int8_t, 512> packed0 = block_load<int8_t, 512>(weights + b0 * 512);
            simd<int8_t, 512> packed1 = block_load<int8_t, 512>(weights + b1 * 512);
            BData0 = packed0.select<256, 1>(256);
            BData1 = packed1.select<256, 1>(256);
            BData0_tik = packed0.select<256, 1>(0);
            BData1_tik = packed1.select<256, 1>(0);
            simd<fp16, 32> pairs0, pairs1;
            pairs0.select<16, 2>(0) = scales_buf.select<16, 1>(0);
            pairs0.select<16, 2>(1) = scales_buf.select<16, 1>(0);
            pairs1.select<16, 2>(0) = scales_buf.select<16, 1>(16);
            pairs1.select<16, 2>(1) = scales_buf.select<16, 1>(16);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                BData0_tik.select<32, 1>(i * 32) *= pairs0;
                BData1_tik.select<32, 1>(i * 32) *= pairs1;
            }
        }
        a_offset += 16 * 256;

        for (uint32_t k = 0; k + 1 < blocks; ++k) {
            Q80_Q41_A_LOAD(tok);
            {
                BData0_tok = BData0;
                BData1_tok = BData1;
                simd<fp16, 32> pairs0, pairs1;
                pairs0.select<16, 2>(0) = scales_buf.select<16, 1>(0);
                pairs0.select<16, 2>(1) = scales_buf.select<16, 1>(0);
                pairs1.select<16, 2>(0) = scales_buf.select<16, 1>(16);
                pairs1.select<16, 2>(1) = scales_buf.select<16, 1>(16);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    BData0_tok.select<32, 1>(i * 32) *= pairs0;
                    BData1_tok.select<32, 1>(i * 32) *= pairs1;
                }
            }
            scales_buf.select<16, 1>(0) = block_load<fp16, 16>(scales + (b0 + k + 1) * 16) * fp16(4);
            scales_buf.select<16, 1>(16) = block_load<fp16, 16>(scales + (b1 + k + 1) * 16) * fp16(4);
            Q80_Q41_DPAS(tik);
            a_offset += 16 * 256;
            Q80_Q41_A_LOAD(tik);
            {
                simd<int8_t, 512> packed0 = block_load<int8_t, 512>(weights + (b0 + k + 1) * 512);
                simd<int8_t, 512> packed1 = block_load<int8_t, 512>(weights + (b1 + k + 1) * 512);
                BData0 = packed0.select<256, 1>(256);
                BData1 = packed1.select<256, 1>(256);
                BData0_tik = packed0.select<256, 1>(0);
                BData1_tik = packed1.select<256, 1>(0);
                simd<fp16, 32> pairs0, pairs1;
                pairs0.select<16, 2>(0) = scales_buf.select<16, 1>(0);
                pairs0.select<16, 2>(1) = scales_buf.select<16, 1>(0);
                pairs1.select<16, 2>(0) = scales_buf.select<16, 1>(16);
                pairs1.select<16, 2>(1) = scales_buf.select<16, 1>(16);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    BData0_tik.select<32, 1>(i * 32) *= pairs0;
                    BData1_tik.select<32, 1>(i * 32) *= pairs1;
                }
            }
            a_offset += 16 * 256;
            Q80_Q41_DPAS(tok);
        }
        Q80_Q41_A_LOAD(tok);
        {
            BData0_tok = BData0;
            BData1_tok = BData1;
            simd<fp16, 32> pairs0, pairs1;
            pairs0.select<16, 2>(0) = scales_buf.select<16, 1>(0);
            pairs0.select<16, 2>(1) = scales_buf.select<16, 1>(0);
            pairs1.select<16, 2>(0) = scales_buf.select<16, 1>(16);
            pairs1.select<16, 2>(1) = scales_buf.select<16, 1>(16);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                BData0_tok.select<32, 1>(i * 32) *= pairs0;
                BData1_tok.select<32, 1>(i * 32) *= pairs1;
            }
        }
        Q80_Q41_DPAS(tik);
        Q80_Q41_DPAS(tok);
#define Q80_Q41_STORE(R) \
        store_2d<float, 16, 8>(outputs, rows * sizeof(float) - 1, tokens - 1, rows * sizeof(float) - 1, output, token + 8 * (R), CData##R##0); \
        store_2d<float, 16, 8>(outputs, rows * sizeof(float) - 1, tokens - 1, rows * sizeof(float) - 1, output + 16, token + 8 * (R), CData##R##1)
        Q80_Q41_STORE(0);
        Q80_Q41_STORE(1);
        Q80_Q41_STORE(2);
        Q80_Q41_STORE(3);
        Q80_Q41_STORE(4);
        Q80_Q41_STORE(5);
        Q80_Q41_STORE(6);
        Q80_Q41_STORE(7);
#undef Q80_Q41_A_DECLARE
#undef Q80_Q41_A_LOAD
#undef Q80_Q41_DPAS
#undef Q80_Q41_STORE
    }
};

ESIMD_INLINE void shuffle_input(const float * inputs, fp16 * outputs, uint32_t token_len, uint32_t input_len, nd_item<2> item);

template <int Batch, int SplitK> struct gemv_q80_kernel {
    const float *  inputs;
    const int8_t * weights;
    const fp16 *   scales;
    float *        outputs;
    uint32_t       columns;
    uint32_t       rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> }; }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        constexpr int local_size = 2 * SplitK;
        slm_init(local_size * Batch * 16 * sizeof(float));
        const uint32_t          lane   = item.get_local_id(0);
        const uint32_t          split  = lane % SplitK;
        const uint32_t          output = item.get_group(0) * 32 + lane / SplitK * 16;
        simd<float, Batch * 16> accum  = 0;
        for (uint32_t k = split; k < columns / 32; k += SplitK) {
            const size_t     block  = size_t(output / 16) * (columns / 32) + k;
            simd<fp16, 256> low, high;
            simd<int8_t, 512> packed = block_load<int8_t, 512>(weights + block * 512);
            simd<fp16, 16>    scale  = block_load<fp16, 16>(scales + block * 16);
            simd<fp16, 32>    pairs;
            pairs.select<16, 2>(0) = scale;
            pairs.select<16, 2>(1) = scale;
            low                    = packed.select<256, 1>(0);
            high                   = packed.select<256, 1>(256);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                low.select<32, 1>(i * 32) *= pairs;
                high.select<32, 1>(i * 32) *= pairs;
            }
            simd<fp16, Batch * 16> a0, a1;
#pragma unroll
            for (int t = 0; t < Batch; ++t) {
                a0.template select<16, 1>(t * 16) = block_load<float, 16>(inputs + size_t(t) * columns + k * 32);
                a1.template select<16, 1>(t * 16) = block_load<float, 16>(inputs + size_t(t) * columns + k * 32 + 16);
            }
            accum = xmx::dpas<8, Batch, float, float, fp16, fp16>(accum, low, a0);
            accum = xmx::dpas<8, Batch, float, float, fp16, fp16>(accum, high, a1);
        }
        slm_block_store<float, Batch * 16>(lane * Batch * 16 * sizeof(float), accum);
        barrier();
        if (split == 0) {
            simd<float, Batch * 16> sum = 0;
#pragma unroll
            for (int s = 0; s < SplitK; ++s) {
                sum += slm_block_load<float, Batch * 16>((lane + s) * Batch * 16 * sizeof(float));
            }
#pragma unroll
            for (int t = 0; t < Batch; ++t) {
                block_store<float, 16>(outputs + size_t(t) * rows + output, sum.template select<16, 1>(t * 16));
            }
        }
    }
};

template <int Batch> void submit_gemv_q80(sycl::queue * stream, const float * input, const int8_t * weights, const fp16 * scales, float * output, uint32_t columns, uint32_t rows) {
    if (columns >= 2048) {
        stream->parallel_for(sycl::nd_range<1>(rows / 32 * 16, 16), gemv_q80_kernel<Batch, 8>{ input, weights, scales, output, columns, rows });
    } else {
        stream->parallel_for(sycl::nd_range<1>(rows / 32 * 8, 8), gemv_q80_kernel<Batch, 4>{ input, weights, scales, output, columns, rows });
    }
}

struct gemv_q80_swiglu_kernel {
    const float *  input;
    const int8_t * gate;
    const int8_t * up;
    float *        output;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> }; }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        constexpr uint32_t columns = 2048;
        constexpr uint32_t rows    = 512;
        constexpr uint32_t split_k = 8;
        constexpr uint32_t groups  = columns / 32;
        const uint32_t lane        = item.get_local_id(0);
        const uint32_t split       = lane % split_k;
        const uint32_t token       = item.get_group(0) / (rows / 32);
        const uint32_t row         = item.get_group(0) % (rows / 32) * 32 + lane / split_k * 16;
        const fp16 *    gate_scale = reinterpret_cast<const fp16 *>(gate + columns * rows);
        const fp16 *    up_scale   = reinterpret_cast<const fp16 *>(up + columns * rows);
        simd<float, 16> gate_sum = 0.0f;
        simd<float, 16> up_sum   = 0.0f;
        slm_init(2 * 16 * 16 * sizeof(float));
        for (uint32_t k = split; k < groups; k += split_k) {
            const size_t       block = size_t(row / 16) * groups + k;
            const simd<fp16, 16> a0  = block_load<float, 16>(input + token * columns + k * 32);
            const simd<fp16, 16> a1  = block_load<float, 16>(input + token * columns + k * 32 + 16);
            for (uint32_t matrix = 0; matrix < 2; ++matrix) {
                const int8_t * weight = matrix == 0 ? gate : up;
                const fp16 *   scales = matrix == 0 ? gate_scale : up_scale;
                simd<int8_t, 512> packed = block_load<int8_t, 512>(weight + block * 512);
                simd<fp16, 16>   scale  = block_load<fp16, 16>(scales + block * 16);
                simd<fp16, 32>   pairs;
                pairs.select<16, 2>(0) = scale;
                pairs.select<16, 2>(1) = scale;
                simd<fp16, 256> low  = packed.select<256, 1>(0);
                simd<fp16, 256> high = packed.select<256, 1>(256);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    low.select<32, 1>(j * 32) *= pairs;
                    high.select<32, 1>(j * 32) *= pairs;
                }
                if (matrix == 0) {
                    gate_sum = xmx::dpas<8, 1, float, float, fp16, fp16>(gate_sum, low, a0);
                    gate_sum = xmx::dpas<8, 1, float, float, fp16, fp16>(gate_sum, high, a1);
                } else {
                    up_sum = xmx::dpas<8, 1, float, float, fp16, fp16>(up_sum, low, a0);
                    up_sum = xmx::dpas<8, 1, float, float, fp16, fp16>(up_sum, high, a1);
                }
            }
        }
        slm_block_store<float, 16>(lane * 16 * sizeof(float), gate_sum);
        slm_block_store<float, 16>((16 + lane) * 16 * sizeof(float), up_sum);
        barrier();
        if (split == 0) {
            simd<float, 16> g = 0.0f;
            simd<float, 16> u = 0.0f;
#pragma unroll
            for (uint32_t s = 0; s < split_k; ++s) {
                g += slm_block_load<float, 16>((lane + s) * 16 * sizeof(float));
                u += slm_block_load<float, 16>((16 + lane + s) * 16 * sizeof(float));
            }
            block_store<float, 16>(output + token * rows + row, (g / (1.0f + exp(-g))) * u);
        }
    }
};

void run_q80(ggml_backend_sycl_context & ctx, const float * input, const int8_t * weights, float * output, uint32_t tokens, uint32_t columns, uint32_t rows, sycl::queue * stream) {
    const auto * scales = reinterpret_cast<const fp16 *>(weights + size_t(columns) * rows);
    switch (tokens) {
        case 1:
            return submit_gemv_q80<1>(stream, input, weights, scales, output, columns, rows);
        case 2:
            return submit_gemv_q80<2>(stream, input, weights, scales, output, columns, rows);
        case 3:
            return submit_gemv_q80<3>(stream, input, weights, scales, output, columns, rows);
        case 4:
            return submit_gemv_q80<4>(stream, input, weights, scales, output, columns, rows);
        case 5:
            return submit_gemv_q80<5>(stream, input, weights, scales, output, columns, rows);
        case 6:
            return submit_gemv_q80<6>(stream, input, weights, scales, output, columns, rows);
        case 7:
            return submit_gemv_q80<7>(stream, input, weights, scales, output, columns, rows);
        case 8:
            return submit_gemv_q80<8>(stream, input, weights, scales, output, columns, rows);
    }
    if (rows <= 128) {
        if (tokens >= 64 && columns >= 256) {
            const size_t                elements = size_t(tokens) * rows;
            ggml_sycl_pool_alloc<float> partial(ctx.pool(), elements * 8);
            float *                     sums = partial.get();
            stream->parallel_for(sycl::nd_range<2>({ rows / 16, (tokens + 7) / 8 * 8 }, { 2, 1 }), gemm_q80_kernel<8, float, 8>{ input, weights, scales, sums, tokens, columns, rows });
            stream->parallel_for(sycl::range<1>(elements), [=](sycl::id<1> i) {
                float value = 0;
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    value += sums[size_t(s) * elements + i[0]];
                }
                output[i[0]] = value;
            });
        } else {
            stream->parallel_for(sycl::nd_range<2>({ rows / 16, (tokens + 7) / 8 }, { 2, 1 }), gemm_q80_kernel<8, float>{ input, weights, scales, output, tokens, columns, rows });
        }
        return;
    }
    if (tokens >= 64 && rows <= 512 && rows % 64 == 0) {
        const uint32_t local_n = rows % 256 == 0 ? 4 : 1;
        stream->parallel_for(sycl::nd_range<2>({ rows / 64, (tokens + 31) / 32 }, { local_n, 1 }), gemm_q80_block_kernel<32, 4, float>{ input, weights, scales, output, tokens, columns, rows });
        return;
    }
    if (tokens >= 64 && columns % 64 == 0) {
        ggml_sycl_pool_alloc<fp16> prepared(ctx.pool(), size_t((tokens + 255) / 256) * 256 * columns);
        fp16 *                     data = prepared.get();
        stream->parallel_for(sycl::nd_range<2>({ 32 * ((columns + 4095) / 4096), (tokens + 63) / 64 * 4 }, { 32, 1 }), [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL { shuffle_input(input, data, tokens, columns, item); });
        if (rows % 64 == 0) {
            if (tokens >= 1024) {
                stream->parallel_for(sycl::nd_range<2>({ rows / 32, (tokens + 63) / 64 }, { 1, 1 }), gemm_q80_block_kernel<64, 2>{ data, weights, scales, output, tokens, columns, rows });
            } else {
                const uint32_t local_n = rows % 256 == 0 ? 4 : 1;
                stream->parallel_for(sycl::nd_range<2>({ rows / 64, (tokens + 31) / 32 }, { local_n, 1 }), gemm_q80_block_kernel<32, 4>{ data, weights, scales, output, tokens, columns, rows });
            }
        } else {
            stream->parallel_for(sycl::nd_range<2>({ rows / 32, (tokens + 63) / 64 }, { 1, 1 }), gemm_q80_block_kernel<64, 2>{ data, weights, scales, output, tokens, columns, rows });
        }
        return;
    }
    ggml_sycl_pool_alloc<fp16> prepared(ctx.pool(), size_t(tokens) * columns);
    fp16 *                     data = prepared.get();
    stream->parallel_for(sycl::range<1>(size_t(tokens) * columns), [=](sycl::id<1> i) { data[i] = fp16(input[i] * 0.25f); });
    stream->parallel_for(sycl::nd_range<2>({ rows / 16, (tokens + 31) / 32 }, { 2, 1 }), gemm_q80_kernel<32>{ data, weights, scales, output, tokens, columns, rows });
}

// 变换逻辑，按照token方向走256步，每步取连续16个元素，然后回到第1步，取 16~31位置的元素.... 取完再走 256~511的token的元素
ESIMD_INLINE void shuffle_input(const float * inputs, fp16 * outputs, uint32_t token_len, uint32_t input_len, nd_item<2> item) {
    constexpr uint32_t block_width = 4096;
    const uint32_t     h           = item.get_group(0);
    const uint32_t     v           = item.get_group(1);
    const uint32_t     local_range = item.get_local_range(0);
    const uint32_t     local_id    = item.get_local_linear_id();
    const uint32_t     token_block = v >> 4;
    const uint32_t     token_inner = v & 0x0f;

#pragma unroll
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t k_offset = h * block_width + (local_id + pass * local_range) * 64;
        if (k_offset >= input_len) {
            continue;
        }

        simd<float, 1024> input_data  = 0.0f;
        simd<fp16, 1024>  output_data = 0.0f;
        uint32_t          read_offset = v * 16 * input_len + k_offset;
#pragma unroll
        for (uint32_t token = 0; token < 16; ++token) {
            if (v * 16 + token < token_len) {
                input_data.template select<64, 1>(token * 64) = block_load<float, 64>(inputs + read_offset);
                read_offset += input_len;
            }
        }

#pragma unroll
        for (uint32_t token = 0; token < 16; ++token) {
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) {
                output_data.template select<16, 1>(k * 256 + token * 16) = input_data.template select<16, 1>(token * 64 + k * 16) / 4.0f;
            }
        }

        uint32_t write_offset = token_block * 256 * input_len + h * 256 * block_width + (local_id + pass * local_range) * 256 * 64 + token_inner * 16 * 16;
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            block_store<fp16, 256>(outputs + write_offset, output_data.template select<256, 1>(k * 256));
            write_offset += 16 * 256;
        }
    }
}

ESIMD_INLINE void
gemm_q4k_xmx16(const fp16 * inputs, const uint8_t * weights, const uint8_t * scales, const fp16 * d, const fp16 * dmin, float * outputs, uint32_t token_len, uint32_t input_len, uint32_t output_len, float * scratch, nd_item<2> item) {
    // ---------------------------------------------------------------------
    // ---------------------------------------------------------------------
    const uint32_t h        = item.get_group(0);
    const uint32_t v        = item.get_group(1);
    const uint32_t local_id = item.get_local_linear_id();

    const uint32_t hh = local_id & 0x07;
    const uint32_t vv = local_id >> 3;

    if (v * 256 + vv * 64 >= token_len || h * 256 + hh * 32 >= output_len) {
        return;
    }

    const uint32_t output = h * 256 + hh * 32;

    uint32_t localOffsetInput = v * 256 * input_len + vv * 64 * 16;

    uint32_t       localOffsetWeightX = 0;
    const uint32_t localOffsetWeightY = output;

    const uint32_t loopNum = input_len / 32;

    const uint32_t blocks_per_row = input_len / 256;

    // ---------------------------------------------------------------------
    // accumulator
    // ---------------------------------------------------------------------
    simd<float, 128> CData00 = 0.0f;
    simd<float, 128> CData10 = 0.0f;
    simd<float, 128> CData20 = 0.0f;
    simd<float, 128> CData30 = 0.0f;
    simd<float, 128> CData40 = 0.0f;
    simd<float, 128> CData50 = 0.0f;
    simd<float, 128> CData60 = 0.0f;
    simd<float, 128> CData70 = 0.0f;

    simd<float, 128> CData01 = 0.0f;
    simd<float, 128> CData11 = 0.0f;
    simd<float, 128> CData21 = 0.0f;
    simd<float, 128> CData31 = 0.0f;
    simd<float, 128> CData41 = 0.0f;
    simd<float, 128> CData51 = 0.0f;
    simd<float, 128> CData61 = 0.0f;
    simd<float, 128> CData71 = 0.0f;

    // ---------------------------------------------------------------------
    // A tik / tok
    // ---------------------------------------------------------------------
    simd<fp16, 128> AData0_tik;
    simd<fp16, 128> AData1_tik;
    simd<fp16, 128> AData2_tik;
    simd<fp16, 128> AData3_tik;
    simd<fp16, 128> AData4_tik;
    simd<fp16, 128> AData5_tik;
    simd<fp16, 128> AData6_tik;
    simd<fp16, 128> AData7_tik;

    simd<fp16, 128> AData0_tok;
    simd<fp16, 128> AData1_tok;
    simd<fp16, 128> AData2_tok;
    simd<fp16, 128> AData3_tok;
    simd<fp16, 128> AData4_tok;
    simd<fp16, 128> AData5_tok;
    simd<fp16, 128> AData6_tok;
    simd<fp16, 128> AData7_tok;

    // ---------------------------------------------------------------------
    // B
    // ---------------------------------------------------------------------
    simd<uint8_t, 512> BData;
    simd<uint8_t, 256> BData0;
    simd<uint8_t, 256> BData1;

    simd<fp16, 256> BData0_tik;
    simd<fp16, 256> BData1_tik;

    simd<fp16, 256> BData0_tok;
    simd<fp16, 256> BData1_tok;

    // ---------------------------------------------------------------------
    // Q4_K metadata
    //
    // scales layout:
    //
    // [N32 tile][K256 block][12][32]
    //
    // 一次缓存完整 K256 metadata，供 8 个 K32 使用。
    // ---------------------------------------------------------------------
    simd<uint8_t, 384> metadata_packed;
    simd<fp16, 32>     metadata_d;
    simd<fp16, 32>     metadata_dmin;

    simd<fp16, 32> scales_buf;
    simd<fp16, 32> zps_buf;

    simd<fp16, 32> s;
    simd<fp16, 32> z;

    // =====================================================================
    // PRIME
    // K32 = 0
    // =====================================================================

    // A low16
    AData0_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
    AData1_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
    AData2_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
    AData3_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
    AData4_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
    AData5_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
    AData6_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
    AData7_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

    // B current K32
    BData.template bit_cast_view<uint32_t>() =
        load_2d<uint32_t, 4, 32, 1, true, false>(const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(weights)), input_len / 2 - 1, output_len - 1, input_len / 2 - 1, localOffsetWeightX, localOffsetWeightY);

#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
        BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64);

        BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 1);

        BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 32);

        BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 33);
    }

    // ---------------------------------------------------------------------
    // Load Q4_K metadata for K256 block 0
    // ---------------------------------------------------------------------
    {
        const uint32_t metadata_block = (output / 32) * blocks_per_row;

        const uint32_t metadata_index = metadata_block * 32;

        metadata_packed = block_load<uint8_t, 384>(scales + metadata_block * 32 * 12);

        // activation shuffle 已经 /4
        metadata_d = block_load<fp16, 32>(d + metadata_index) * fp16(4.0f);

        metadata_dmin = block_load<fp16, 32>(dmin + metadata_index) * fp16(-4.0f);
    }

    // subgroup 0
    {
        simd<uint8_t, 32> scale_codes = metadata_packed.template select<32, 1>(0) & 0x3f;

        simd<uint8_t, 32> min_codes = metadata_packed.template select<32, 1>(4 * 32) & 0x3f;

        scales_buf = metadata_d * simd<fp16, 32>(scale_codes);

        zps_buf = metadata_dmin * simd<fp16, 32>(min_codes);
    }

    // current low nibble -> tik
    BData0_tik = BData0 & 0x0f;
    BData1_tik = BData1 & 0x0f;

    s.template select<16, 2>(0) = scales_buf.template select<16, 1>(0);
    s.template select<16, 2>(1) = s.template select<16, 2>(0);

    z.template select<16, 2>(0) = zps_buf.template select<16, 1>(0);
    z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        BData0_tik.template select<32, 1>(j * 32) = BData0_tik.template select<32, 1>(j * 32) * s + z;
    }

    s.template select<16, 2>(0) = scales_buf.template select<16, 1>(16);
    s.template select<16, 2>(1) = s.template select<16, 2>(0);

    z.template select<16, 2>(0) = zps_buf.template select<16, 1>(16);
    z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        BData1_tik.template select<32, 1>(j * 32) = BData1_tik.template select<32, 1>(j * 32) * s + z;
    }

    // 跳到 current K32 high16
    localOffsetInput += 16 * 256;

    // B 下一次直接进入下一 K32
    localOffsetWeightX += 4;

    // =====================================================================
    // PIPELINE
    // =====================================================================

    for (uint32_t k32 = 0; k32 < loopNum - 1; ++k32) {
        // ================================================================
        // 1. 当前 K32 high16 -> tok
        // ================================================================

        AData0_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
        AData1_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
        AData2_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
        AData3_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
        AData4_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
        AData5_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
        AData6_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
        AData7_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

        BData0_tok = BData0 >> 4;
        BData1_tok = BData1 >> 4;

        s.template select<16, 2>(0) = scales_buf.template select<16, 1>(0);
        s.template select<16, 2>(1) = s.template select<16, 2>(0);

        z.template select<16, 2>(0) = zps_buf.template select<16, 1>(0);
        z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            BData0_tok.template select<32, 1>(j * 32) = BData0_tok.template select<32, 1>(j * 32) * s + z;
        }

        s.template select<16, 2>(0) = scales_buf.template select<16, 1>(16);
        s.template select<16, 2>(1) = s.template select<16, 2>(0);

        z.template select<16, 2>(0) = zps_buf.template select<16, 1>(16);
        z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            BData1_tok.template select<32, 1>(j * 32) = BData1_tok.template select<32, 1>(j * 32) * s + z;
        }

        // ================================================================
        // 2. 准备 NEXT K32 metadata
        //
        // 注意：
        // 当前 tok 已经完成 dequant，所以这里可以覆盖 scales_buf/zps_buf。
        // ================================================================

        const uint32_t next_k32 = k32 + 1;

        const uint32_t next_subgroup = next_k32 & 0x07;

        const uint32_t next_q4k_block = next_k32 >> 3;

        // 跨 K256 才重新加载 metadata
        if (next_subgroup == 0) {
            const uint32_t metadata_block = (output / 32) * blocks_per_row + next_q4k_block;

            const uint32_t metadata_index = metadata_block * 32;

            metadata_packed = block_load<uint8_t, 384>(scales + metadata_block * 32 * 12);

            metadata_d = block_load<fp16, 32>(d + metadata_index) * fp16(4.0f);

            metadata_dmin = block_load<fp16, 32>(dmin + metadata_index) * fp16(-4.0f);
        }

        // decode NEXT subgroup
        {
            simd<uint8_t, 32> scale_codes;
            simd<uint8_t, 32> min_codes;

            if (next_subgroup < 4) {
                scale_codes = metadata_packed.template select<32, 1>(next_subgroup * 32) & 0x3f;

                min_codes = metadata_packed.template select<32, 1>((next_subgroup + 4) * 32) & 0x3f;
            } else {
                scale_codes = (metadata_packed.template select<32, 1>((next_subgroup + 4) * 32) & 0x0f) | ((metadata_packed.template select<32, 1>((next_subgroup - 4) * 32) >> 6) << 4);

                min_codes = (metadata_packed.template select<32, 1>((next_subgroup + 4) * 32) >> 4) | ((metadata_packed.template select<32, 1>(next_subgroup * 32) >> 6) << 4);
            }

            scales_buf = metadata_d * simd<fp16, 32>(scale_codes);

            zps_buf = metadata_dmin * simd<fp16, 32>(min_codes);
        }

        // ================================================================
        // 3. DPAS current tik
        //
        // NEXT metadata load/decode 已经发出，可以和 DPAS overlap
        // ================================================================

        CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tik, AData0_tik);
        CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tik, AData1_tik);
        CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tik, AData2_tik);
        CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tik, AData3_tik);
        CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tik, AData4_tik);
        CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tik, AData5_tik);
        CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tik, AData6_tik);
        CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tik, AData7_tik);

        CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tik, AData0_tik);
        CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tik, AData1_tik);
        CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tik, AData2_tik);
        CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tik, AData3_tik);
        CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tik, AData4_tik);
        CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tik, AData5_tik);
        CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tik, AData6_tik);
        CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tik, AData7_tik);

        // ================================================================
        // 4. NEXT K32 low16 -> tik
        // ================================================================

        localOffsetInput += 16 * 256;

        AData0_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
        AData1_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
        AData2_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
        AData3_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
        AData4_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
        AData5_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
        AData6_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
        AData7_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

        BData.template bit_cast_view<uint32_t>() =
            load_2d<uint32_t, 4, 32, 1, true, false>(const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(weights)), input_len / 2 - 1, output_len - 1, input_len / 2 - 1, localOffsetWeightX, localOffsetWeightY);

#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64);

            BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 1);

            BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 32);

            BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 33);
        }

        BData0_tik = BData0 & 0x0f;
        BData1_tik = BData1 & 0x0f;

        s.template select<16, 2>(0) = scales_buf.template select<16, 1>(0);
        s.template select<16, 2>(1) = s.template select<16, 2>(0);

        z.template select<16, 2>(0) = zps_buf.template select<16, 1>(0);
        z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            BData0_tik.template select<32, 1>(j * 32) = BData0_tik.template select<32, 1>(j * 32) * s + z;
        }

        s.template select<16, 2>(0) = scales_buf.template select<16, 1>(16);
        s.template select<16, 2>(1) = s.template select<16, 2>(0);

        z.template select<16, 2>(0) = zps_buf.template select<16, 1>(16);
        z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            BData1_tik.template select<32, 1>(j * 32) = BData1_tik.template select<32, 1>(j * 32) * s + z;
        }

        localOffsetInput += 16 * 256;
        localOffsetWeightX += 4;

        // ================================================================
        // 5. DPAS current tok
        // ================================================================

        CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tok, AData0_tok);
        CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tok, AData1_tok);
        CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tok, AData2_tok);
        CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tok, AData3_tok);
        CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tok, AData4_tok);
        CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tok, AData5_tok);
        CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tok, AData6_tok);
        CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tok, AData7_tok);

        CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tok, AData0_tok);
        CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tok, AData1_tok);
        CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tok, AData2_tok);
        CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tok, AData3_tok);
        CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tok, AData4_tok);
        CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tok, AData5_tok);
        CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tok, AData6_tok);
        CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tok, AData7_tok);
    }

    // =====================================================================
    // EPILOGUE
    // 最后一个 K32
    // =====================================================================

    AData0_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
    AData1_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
    AData2_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
    AData3_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
    AData4_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
    AData5_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
    AData6_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
    AData7_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

    BData0_tok = BData0 >> 4;
    BData1_tok = BData1 >> 4;

    s.template select<16, 2>(0) = scales_buf.template select<16, 1>(0);
    s.template select<16, 2>(1) = s.template select<16, 2>(0);

    z.template select<16, 2>(0) = zps_buf.template select<16, 1>(0);
    z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        BData0_tok.template select<32, 1>(j * 32) = BData0_tok.template select<32, 1>(j * 32) * s + z;
    }

    s.template select<16, 2>(0) = scales_buf.template select<16, 1>(16);
    s.template select<16, 2>(1) = s.template select<16, 2>(0);

    z.template select<16, 2>(0) = zps_buf.template select<16, 1>(16);
    z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        BData1_tok.template select<32, 1>(j * 32) = BData1_tok.template select<32, 1>(j * 32) * s + z;
    }

    // final tik
    CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tik, AData0_tik);
    CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tik, AData1_tik);
    CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tik, AData2_tik);
    CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tik, AData3_tik);
    CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tik, AData4_tik);
    CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tik, AData5_tik);
    CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tik, AData6_tik);
    CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tik, AData7_tik);

    CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tik, AData0_tik);
    CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tik, AData1_tik);
    CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tik, AData2_tik);
    CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tik, AData3_tik);
    CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tik, AData4_tik);
    CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tik, AData5_tik);
    CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tik, AData6_tik);
    CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tik, AData7_tik);

    // final tok
    CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tok, AData0_tok);
    CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tok, AData1_tok);
    CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tok, AData2_tok);
    CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tok, AData3_tok);
    CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tok, AData4_tok);
    CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tok, AData5_tok);
    CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tok, AData6_tok);
    CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tok, AData7_tok);

    CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tok, AData0_tok);
    CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tok, AData1_tok);
    CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tok, AData2_tok);
    CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tok, AData3_tok);
    CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tok, AData4_tok);
    CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tok, AData5_tok);
    CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tok, AData6_tok);
    CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tok, AData7_tok);

    // =====================================================================
    // STORE
    // 完全恢复 Q4_1 output mapping
    // =====================================================================

    uint32_t output_x = h * 256 + hh * 32;

    uint32_t output_y = v * 256 + vv * 64;

    float * write_buffer = outputs;

    uint32_t surface_height = token_len - 1;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x, output_y, CData00);

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x + 16, output_y, CData01);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x, output_y, CData10);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x + 16, output_y, CData11);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x, output_y, CData20);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x + 16, output_y, CData21);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x, output_y, CData30);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x + 16, output_y, CData31);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x, output_y, CData40);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x + 16, output_y, CData41);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x, output_y, CData50);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x + 16, output_y, CData51);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x, output_y, CData60);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x + 16, output_y, CData61);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x, output_y, CData70);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height, output_len * sizeof(float) - 1, output_x + 16, output_y, CData71);
}

struct gemm_q4k_kernel {
    const fp16 *    inputs;
    const uint8_t * weights;
    const uint8_t * scales;
    const fp16 *    d;
    const fp16 *    dmin;
    float *         outputs;
    uint32_t        token_len;
    uint32_t        input_len;
    uint32_t        output_len;
    float *         scratch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
        };
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL { gemm_q4k_xmx16(inputs, weights, scales, d, dmin, outputs, token_len, input_len, output_len, scratch, item); }
};

ESIMD_INLINE void gemm_q5k_xmx16(const fp16 *    inputs,
                                 const uint8_t * weights_low,
                                 const uint8_t * weights_high,
                                 const uint8_t * scales,
                                 const fp16 *    d,
                                 const fp16 *    dmin,
                                 float *         outputs,
                                 uint32_t        token_len,
                                 uint32_t        input_len,
                                 uint32_t        output_len,
                                 float *         scratch,
                                 nd_item<2>      item) {
    // ---------------------------------------------------------------------
    // ---------------------------------------------------------------------
    const uint32_t h        = item.get_group(0);
    const uint32_t v        = item.get_group(1);
    const uint32_t local_id = item.get_local_linear_id();

    const uint32_t hh = local_id & 0x07;
    const uint32_t vv = local_id >> 3;

    if (input_len == 0 || v * 256 + vv * 64 >= token_len || h * 256 + hh * 32 >= output_len) {
        return;
    }

    const uint32_t output = h * 256 + hh * 32;

    uint32_t localOffsetInput = v * 256 * input_len + vv * 64 * 16;

    uint32_t       localOffsetWeightX = 0;
    const uint32_t localOffsetWeightY = output;

    const uint32_t loopNum = input_len / 32;

    const uint32_t blocks_per_row = input_len / 256;

    // ---------------------------------------------------------------------
    // accumulator
    // ---------------------------------------------------------------------
    simd<float, 128> CData00 = 0.0f;
    simd<float, 128> CData10 = 0.0f;
    simd<float, 128> CData20 = 0.0f;
    simd<float, 128> CData30 = 0.0f;
    simd<float, 128> CData40 = 0.0f;
    simd<float, 128> CData50 = 0.0f;
    simd<float, 128> CData60 = 0.0f;
    simd<float, 128> CData70 = 0.0f;

    simd<float, 128> CData01 = 0.0f;
    simd<float, 128> CData11 = 0.0f;
    simd<float, 128> CData21 = 0.0f;
    simd<float, 128> CData31 = 0.0f;
    simd<float, 128> CData41 = 0.0f;
    simd<float, 128> CData51 = 0.0f;
    simd<float, 128> CData61 = 0.0f;
    simd<float, 128> CData71 = 0.0f;

    // ---------------------------------------------------------------------
    // A tik / tok
    // ---------------------------------------------------------------------
    simd<fp16, 128> AData0_tik;
    simd<fp16, 128> AData1_tik;
    simd<fp16, 128> AData2_tik;
    simd<fp16, 128> AData3_tik;
    simd<fp16, 128> AData4_tik;
    simd<fp16, 128> AData5_tik;
    simd<fp16, 128> AData6_tik;
    simd<fp16, 128> AData7_tik;

    simd<fp16, 128> AData0_tok;
    simd<fp16, 128> AData1_tok;
    simd<fp16, 128> AData2_tok;
    simd<fp16, 128> AData3_tok;
    simd<fp16, 128> AData4_tok;
    simd<fp16, 128> AData5_tok;
    simd<fp16, 128> AData6_tok;
    simd<fp16, 128> AData7_tok;

    // ---------------------------------------------------------------------
    // B
    // ---------------------------------------------------------------------
    // One compressed K32 high-bit tile. No expanded qh tile is kept live.
    simd<uint16_t, 64> qhData;
    size_t             localOffsetQh = static_cast<size_t>(output / 32) * blocks_per_row * 1024;

    simd<uint8_t, 512> BData;
    simd<uint8_t, 256> BData0;
    simd<uint8_t, 256> BData1;

    simd<fp16, 256> BData0_tik;
    simd<fp16, 256> BData1_tik;

    simd<fp16, 256> BData0_tok;
    simd<fp16, 256> BData1_tok;

    // ---------------------------------------------------------------------
    // Q4_K metadata
    //
    // scales layout:
    //
    // [N32 tile][K256 block][12][32]
    //
    // 一次缓存完整 K256 metadata，供 8 个 K32 使用。
    // ---------------------------------------------------------------------
    simd<uint8_t, 384> metadata_packed;
    simd<fp16, 32>     metadata_d;
    simd<fp16, 32>     metadata_dmin;

    simd<fp16, 32> scales_buf;
    simd<fp16, 32> zps_buf;

    simd<fp16, 32> s;
    simd<fp16, 32> z;

    // =====================================================================
    // PRIME
    // K32 = 0
    // =====================================================================

    // The high-bit tile is consumed after the independent A/qs/metadata loads.
    qhData = block_load<uint16_t, 64>(reinterpret_cast<const uint16_t *>(weights_high + localOffsetQh));

    // A low16
    AData0_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
    AData1_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
    AData2_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
    AData3_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
    AData4_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
    AData5_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
    AData6_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
    AData7_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

    // B current K32
    BData.template bit_cast_view<uint32_t>() =
        load_2d<uint32_t, 4, 32, 1, true, false>(const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(weights_low)), input_len / 2 - 1, output_len - 1, input_len / 2 - 1, localOffsetWeightX, localOffsetWeightY);

#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
        BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64);

        BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 1);

        BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 32);

        BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 33);
    }

    // ---------------------------------------------------------------------
    // Load Q4_K metadata for K256 block 0
    // ---------------------------------------------------------------------
    {
        const uint32_t metadata_block = (output / 32) * blocks_per_row;

        const uint32_t metadata_index = metadata_block * 32;

        metadata_packed = block_load<uint8_t, 384>(scales + metadata_block * 32 * 12);

        // activation shuffle 已经 /4
        metadata_d = block_load<fp16, 32>(d + metadata_index) * fp16(4.0f);

        metadata_dmin = block_load<fp16, 32>(dmin + metadata_index) * fp16(-4.0f);
    }

    // subgroup 0
    {
        simd<uint8_t, 32> scale_codes = metadata_packed.template select<32, 1>(0) & 0x3f;

        simd<uint8_t, 32> min_codes = metadata_packed.template select<32, 1>(4 * 32) & 0x3f;

        scales_buf = metadata_d * simd<fp16, 32>(scale_codes);

        zps_buf = metadata_dmin * simd<fp16, 32>(min_codes);
    }

    // current low nibble -> tik

    s.template select<16, 2>(0) = scales_buf.template select<16, 1>(0);
    s.template select<16, 2>(1) = s.template select<16, 2>(0);

    z.template select<16, 2>(0) = zps_buf.template select<16, 1>(0);
    z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        // One uint16 holds the bit5 of two adjacent K elements in its bytes.
        // Shift directly into bit4/bit12: no odd/even lane interleave.
        simd<uint16_t, 16> bit5;
        if (j < 4) {
            bit5 = (qhData.template select<16, 1>(0) << (4 - j)) & 0x1010;
        } else {
            bit5 = (qhData.template select<16, 1>(0) >> (j - 4)) & 0x1010;
        }
        simd<uint16_t, 16> quant_pair             = (BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) & 0x0f0f) | bit5;
        simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<uint8_t>().read();
        BData0_tik.template select<32, 1>(j * 32) = values * s + z;
    }

    s.template select<16, 2>(0) = scales_buf.template select<16, 1>(16);
    s.template select<16, 2>(1) = s.template select<16, 2>(0);

    z.template select<16, 2>(0) = zps_buf.template select<16, 1>(16);
    z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        // One uint16 holds the bit5 of two adjacent K elements in its bytes.
        // Shift directly into bit4/bit12: no odd/even lane interleave.
        simd<uint16_t, 16> bit5;
        if (j < 4) {
            bit5 = (qhData.template select<16, 1>(16) << (4 - j)) & 0x1010;
        } else {
            bit5 = (qhData.template select<16, 1>(16) >> (j - 4)) & 0x1010;
        }
        simd<uint16_t, 16> quant_pair             = (BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) & 0x0f0f) | bit5;
        simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<uint8_t>().read();
        BData1_tik.template select<32, 1>(j * 32) = values * s + z;
    }

    // 跳到 current K32 high16
    localOffsetInput += 16 * 256;

    // B 下一次直接进入下一 K32
    localOffsetWeightX += 4;

    // =====================================================================
    // PIPELINE
    // =====================================================================

    for (uint32_t k32 = 0; k32 < loopNum - 1; ++k32) {
        // ================================================================
        // 1. 当前 K32 high16 -> tok
        // ================================================================

        AData0_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
        AData1_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
        AData2_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
        AData3_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
        AData4_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
        AData5_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
        AData6_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
        AData7_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

        s.template select<16, 2>(0) = scales_buf.template select<16, 1>(0);
        s.template select<16, 2>(1) = s.template select<16, 2>(0);

        z.template select<16, 2>(0) = zps_buf.template select<16, 1>(0);
        z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            // One uint16 holds the bit5 of two adjacent K elements in its bytes.
            // Shift directly into bit4/bit12: no odd/even lane interleave.
            simd<uint16_t, 16> bit5;
            if (j < 4) {
                bit5 = (qhData.template select<16, 1>(32) << (4 - j)) & 0x1010;
            } else {
                bit5 = (qhData.template select<16, 1>(32) >> (j - 4)) & 0x1010;
            }
            simd<uint16_t, 16> quant_pair             = ((BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) >> 4) & 0x0f0f) | bit5;
            simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<uint8_t>().read();
            BData0_tok.template select<32, 1>(j * 32) = values * s + z;
        }

        s.template select<16, 2>(0) = scales_buf.template select<16, 1>(16);
        s.template select<16, 2>(1) = s.template select<16, 2>(0);

        z.template select<16, 2>(0) = zps_buf.template select<16, 1>(16);
        z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            // One uint16 holds the bit5 of two adjacent K elements in its bytes.
            // Shift directly into bit4/bit12: no odd/even lane interleave.
            simd<uint16_t, 16> bit5;
            if (j < 4) {
                bit5 = (qhData.template select<16, 1>(48) << (4 - j)) & 0x1010;
            } else {
                bit5 = (qhData.template select<16, 1>(48) >> (j - 4)) & 0x1010;
            }
            simd<uint16_t, 16> quant_pair             = ((BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) >> 4) & 0x0f0f) | bit5;
            simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<uint8_t>().read();
            BData1_tok.template select<32, 1>(j * 32) = values * s + z;
        }

        // ================================================================
        // 2. 准备 NEXT K32 metadata
        //
        // 注意：
        // 当前 tok 已经完成 dequant，所以这里可以覆盖 scales_buf/zps_buf。
        // ================================================================

        // Current tok has consumed both qh halves. Reuse the same 128 B buffer.
        // Do not expand NEXT qh until the NEXT tik dequantization below.
        localOffsetQh += 128;
        qhData = block_load<uint16_t, 64>(reinterpret_cast<const uint16_t *>(weights_high + localOffsetQh));

        const uint32_t next_k32 = k32 + 1;

        const uint32_t next_subgroup = next_k32 & 0x07;

        const uint32_t next_q4k_block = next_k32 >> 3;

        // 跨 K256 才重新加载 metadata
        if (next_subgroup == 0) {
            const uint32_t metadata_block = (output / 32) * blocks_per_row + next_q4k_block;

            const uint32_t metadata_index = metadata_block * 32;

            metadata_packed = block_load<uint8_t, 384>(scales + metadata_block * 32 * 12);

            metadata_d = block_load<fp16, 32>(d + metadata_index) * fp16(4.0f);

            metadata_dmin = block_load<fp16, 32>(dmin + metadata_index) * fp16(-4.0f);
        }

        // decode NEXT subgroup
        {
            simd<uint8_t, 32> scale_codes;
            simd<uint8_t, 32> min_codes;

            if (next_subgroup < 4) {
                scale_codes = metadata_packed.template select<32, 1>(next_subgroup * 32) & 0x3f;

                min_codes = metadata_packed.template select<32, 1>((next_subgroup + 4) * 32) & 0x3f;
            } else {
                scale_codes = (metadata_packed.template select<32, 1>((next_subgroup + 4) * 32) & 0x0f) | ((metadata_packed.template select<32, 1>((next_subgroup - 4) * 32) >> 6) << 4);

                min_codes = (metadata_packed.template select<32, 1>((next_subgroup + 4) * 32) >> 4) | ((metadata_packed.template select<32, 1>(next_subgroup * 32) >> 6) << 4);
            }

            scales_buf = metadata_d * simd<fp16, 32>(scale_codes);

            zps_buf = metadata_dmin * simd<fp16, 32>(min_codes);
        }

        // ================================================================
        // 3. DPAS current tik
        //
        // Load/decode are placed before DPAS; actual overlap requires ISA/timing verification.
        // ================================================================

        CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tik, AData0_tik);
        CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tik, AData1_tik);
        CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tik, AData2_tik);
        CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tik, AData3_tik);
        CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tik, AData4_tik);
        CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tik, AData5_tik);
        CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tik, AData6_tik);
        CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tik, AData7_tik);

        CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tik, AData0_tik);
        CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tik, AData1_tik);
        CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tik, AData2_tik);
        CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tik, AData3_tik);
        CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tik, AData4_tik);
        CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tik, AData5_tik);
        CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tik, AData6_tik);
        CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tik, AData7_tik);

        // ================================================================
        // 4. NEXT K32 low16 -> tik
        // ================================================================

        localOffsetInput += 16 * 256;

        AData0_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
        AData1_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
        AData2_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
        AData3_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
        AData4_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
        AData5_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
        AData6_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
        AData7_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

        BData.template bit_cast_view<uint32_t>() =
            load_2d<uint32_t, 4, 32, 1, true, false>(const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(weights_low)), input_len / 2 - 1, output_len - 1, input_len / 2 - 1, localOffsetWeightX, localOffsetWeightY);

#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64);

            BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 1);

            BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 32);

            BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 33);
        }

        s.template select<16, 2>(0) = scales_buf.template select<16, 1>(0);
        s.template select<16, 2>(1) = s.template select<16, 2>(0);

        z.template select<16, 2>(0) = zps_buf.template select<16, 1>(0);
        z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            // One uint16 holds the bit5 of two adjacent K elements in its bytes.
            // Shift directly into bit4/bit12: no odd/even lane interleave.
            simd<uint16_t, 16> bit5;
            if (j < 4) {
                bit5 = (qhData.template select<16, 1>(0) << (4 - j)) & 0x1010;
            } else {
                bit5 = (qhData.template select<16, 1>(0) >> (j - 4)) & 0x1010;
            }
            simd<uint16_t, 16> quant_pair             = (BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) & 0x0f0f) | bit5;
            simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<uint8_t>().read();
            BData0_tik.template select<32, 1>(j * 32) = values * s + z;
        }

        s.template select<16, 2>(0) = scales_buf.template select<16, 1>(16);
        s.template select<16, 2>(1) = s.template select<16, 2>(0);

        z.template select<16, 2>(0) = zps_buf.template select<16, 1>(16);
        z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            // One uint16 holds the bit5 of two adjacent K elements in its bytes.
            // Shift directly into bit4/bit12: no odd/even lane interleave.
            simd<uint16_t, 16> bit5;
            if (j < 4) {
                bit5 = (qhData.template select<16, 1>(16) << (4 - j)) & 0x1010;
            } else {
                bit5 = (qhData.template select<16, 1>(16) >> (j - 4)) & 0x1010;
            }
            simd<uint16_t, 16> quant_pair             = (BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) & 0x0f0f) | bit5;
            simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<uint8_t>().read();
            BData1_tik.template select<32, 1>(j * 32) = values * s + z;
        }

        localOffsetInput += 16 * 256;
        localOffsetWeightX += 4;

        // ================================================================
        // 5. DPAS current tok
        // ================================================================

        CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tok, AData0_tok);
        CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tok, AData1_tok);
        CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tok, AData2_tok);
        CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tok, AData3_tok);
        CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tok, AData4_tok);
        CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tok, AData5_tok);
        CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tok, AData6_tok);
        CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tok, AData7_tok);

        CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tok, AData0_tok);
        CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tok, AData1_tok);
        CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tok, AData2_tok);
        CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tok, AData3_tok);
        CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tok, AData4_tok);
        CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tok, AData5_tok);
        CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tok, AData6_tok);
        CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tok, AData7_tok);
    }

    // =====================================================================
    // EPILOGUE
    // 最后一个 K32
    // =====================================================================

    AData0_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
    AData1_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
    AData2_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
    AData3_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
    AData4_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
    AData5_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
    AData6_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
    AData7_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

    s.template select<16, 2>(0) = scales_buf.template select<16, 1>(0);
    s.template select<16, 2>(1) = s.template select<16, 2>(0);

    z.template select<16, 2>(0) = zps_buf.template select<16, 1>(0);
    z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        // One uint16 holds the bit5 of two adjacent K elements in its bytes.
        // Shift directly into bit4/bit12: no odd/even lane interleave.
        simd<uint16_t, 16> bit5;
        if (j < 4) {
            bit5 = (qhData.template select<16, 1>(32) << (4 - j)) & 0x1010;
        } else {
            bit5 = (qhData.template select<16, 1>(32) >> (j - 4)) & 0x1010;
        }
        simd<uint16_t, 16> quant_pair             = ((BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) >> 4) & 0x0f0f) | bit5;
        simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<uint8_t>().read();
        BData0_tok.template select<32, 1>(j * 32) = values * s + z;
    }

    s.template select<16, 2>(0) = scales_buf.template select<16, 1>(16);
    s.template select<16, 2>(1) = s.template select<16, 2>(0);

    z.template select<16, 2>(0) = zps_buf.template select<16, 1>(16);
    z.template select<16, 2>(1) = z.template select<16, 2>(0);

#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        // One uint16 holds the bit5 of two adjacent K elements in its bytes.
        // Shift directly into bit4/bit12: no odd/even lane interleave.
        simd<uint16_t, 16> bit5;
        if (j < 4) {
            bit5 = (qhData.template select<16, 1>(48) << (4 - j)) & 0x1010;
        } else {
            bit5 = (qhData.template select<16, 1>(48) >> (j - 4)) & 0x1010;
        }
        simd<uint16_t, 16> quant_pair             = ((BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) >> 4) & 0x0f0f) | bit5;
        simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<uint8_t>().read();
        BData1_tok.template select<32, 1>(j * 32) = values * s + z;
    }

    // final tik
    CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tik, AData0_tik);
    CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tik, AData1_tik);
    CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tik, AData2_tik);
    CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tik, AData3_tik);
    CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tik, AData4_tik);
    CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tik, AData5_tik);
    CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tik, AData6_tik);
    CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tik, AData7_tik);

    CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tik, AData0_tik);
    CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tik, AData1_tik);
    CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tik, AData2_tik);
    CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tik, AData3_tik);
    CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tik, AData4_tik);
    CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tik, AData5_tik);
    CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tik, AData6_tik);
    CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tik, AData7_tik);

    // final tok
    CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tok, AData0_tok);
    CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tok, AData1_tok);
    CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tok, AData2_tok);
    CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tok, AData3_tok);
    CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tok, AData4_tok);
    CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tok, AData5_tok);
    CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tok, AData6_tok);
    CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tok, AData7_tok);

    CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tok, AData0_tok);
    CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tok, AData1_tok);
    CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tok, AData2_tok);
    CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tok, AData3_tok);
    CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tok, AData4_tok);
    CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tok, AData5_tok);
    CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tok, AData6_tok);
    CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tok, AData7_tok);

    // =====================================================================
    // STORE
    // 完全恢复 Q4_1 output mapping
    // =====================================================================

    uint32_t output_x = h * 256 + hh * 32;

    uint32_t output_y = v * 256 + vv * 64;

    float * write_buffer = outputs;

    uint32_t surface_height = token_len;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData00);

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData01);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData10);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData11);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData20);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData21);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData30);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData31);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData40);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData41);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData50);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData51);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData60);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData61);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData70);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData71);
}

struct gemm_q5k_kernel {
    const fp16 *    inputs;
    const uint8_t * weights_low;
    const uint8_t * weights_high;
    const uint8_t * scales;
    const fp16 *    d;
    const fp16 *    dmin;
    float *         outputs;
    uint32_t        token_len;
    uint32_t        input_len;
    uint32_t        output_len;
    float *         scratch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
        };
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL { gemm_q5k_xmx16(inputs, weights_low, weights_high, scales, d, dmin, outputs, token_len, input_len, output_len, scratch, item); }
};

ESIMD_INLINE void gemm_q6k_xmx16(const fp16 *    inputs,
                                 const uint8_t * weights_low,
                                 const uint8_t * weights_high,
                                 const int8_t *  scales,
                                 const fp16 *    d,
                                 float *         outputs,
                                 uint32_t        token_len,
                                 uint32_t        input_len,
                                 uint32_t        output_len,
                                 float *         scratch,
                                 nd_item<2>      item) {
    // ---------------------------------------------------------------------
    // ---------------------------------------------------------------------
    const uint32_t h        = item.get_group(0);
    const uint32_t v        = item.get_group(1);
    const uint32_t local_id = item.get_local_linear_id();

    const uint32_t hh = local_id & 0x07;
    const uint32_t vv = local_id >> 3;

    if (input_len == 0 || v * 256 + vv * 64 >= token_len || h * 256 + hh * 32 >= output_len) {
        return;
    }

    const uint32_t output = h * 256 + hh * 32;

    uint32_t localOffsetInput = v * 256 * input_len + vv * 64 * 16;

    uint32_t       localOffsetWeightX = 0;
    const uint32_t localOffsetWeightY = output;

    const uint32_t loopNum = input_len / 32;

    const uint32_t blocks_per_row = input_len / 256;

    // ---------------------------------------------------------------------
    // accumulator
    // ---------------------------------------------------------------------
    simd<float, 128> CData00 = 0.0f;
    simd<float, 128> CData10 = 0.0f;
    simd<float, 128> CData20 = 0.0f;
    simd<float, 128> CData30 = 0.0f;
    simd<float, 128> CData40 = 0.0f;
    simd<float, 128> CData50 = 0.0f;
    simd<float, 128> CData60 = 0.0f;
    simd<float, 128> CData70 = 0.0f;

    simd<float, 128> CData01 = 0.0f;
    simd<float, 128> CData11 = 0.0f;
    simd<float, 128> CData21 = 0.0f;
    simd<float, 128> CData31 = 0.0f;
    simd<float, 128> CData41 = 0.0f;
    simd<float, 128> CData51 = 0.0f;
    simd<float, 128> CData61 = 0.0f;
    simd<float, 128> CData71 = 0.0f;

    // ---------------------------------------------------------------------
    // A tik / tok
    // ---------------------------------------------------------------------
    simd<fp16, 128> AData0_tik;
    simd<fp16, 128> AData1_tik;
    simd<fp16, 128> AData2_tik;
    simd<fp16, 128> AData3_tik;
    simd<fp16, 128> AData4_tik;
    simd<fp16, 128> AData5_tik;
    simd<fp16, 128> AData6_tik;
    simd<fp16, 128> AData7_tik;

    simd<fp16, 128> AData0_tok;
    simd<fp16, 128> AData1_tok;
    simd<fp16, 128> AData2_tok;
    simd<fp16, 128> AData3_tok;
    simd<fp16, 128> AData4_tok;
    simd<fp16, 128> AData5_tok;
    simd<fp16, 128> AData6_tok;
    simd<fp16, 128> AData7_tok;

    // ---------------------------------------------------------------------
    // B
    // ---------------------------------------------------------------------
    // One compressed K32 high-bit tile. No expanded qh tile is kept live.
    simd<uint16_t, 128> qhData;
    size_t              localOffsetQh = static_cast<size_t>(output / 32) * blocks_per_row * 2048;

    simd<uint8_t, 512> BData;
    simd<uint8_t, 256> BData0;
    simd<uint8_t, 256> BData1;

    simd<fp16, 256> BData0_tik;
    simd<fp16, 256> BData1_tik;

    simd<fp16, 256> BData0_tok;
    simd<fp16, 256> BData1_tok;

    // ---------------------------------------------------------------------
    // Q6_K metadata
    //
    // scales layout (each low/high K16 uses a different scale):
    //
    // [N32 tile][K256 block][16][32], signed int8 scales
    //
    // 一次缓存完整 K256 metadata，供 8 个 K32 使用。
    // ---------------------------------------------------------------------
    simd<int8_t, 512> metadata_packed;
    simd<fp16, 32>    metadata_d;

    simd<fp16, 32> scales_buf;

    simd<fp16, 32> s;

    // =====================================================================
    // PRIME
    // K32 = 0
    // =====================================================================

    // The high-bit tile is consumed after the independent A/qs/metadata loads.
    qhData = block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(weights_high + localOffsetQh));

    // A low16
    AData0_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
    AData1_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
    AData2_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
    AData3_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
    AData4_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
    AData5_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
    AData6_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
    AData7_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

    // B current K32
    BData.template bit_cast_view<uint32_t>() =
        load_2d<uint32_t, 4, 32, 1, true, false>(const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(weights_low)), input_len / 2 - 1, output_len - 1, input_len / 2 - 1, localOffsetWeightX, localOffsetWeightY);

#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
        BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64);

        BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 1);

        BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 32);

        BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 33);
    }

    // ---------------------------------------------------------------------
    // Load Q6_K metadata for K256 block 0
    // ---------------------------------------------------------------------
    {
        const uint32_t metadata_block = (output / 32) * blocks_per_row;

        const uint32_t metadata_index = metadata_block * 32;

        metadata_packed = block_load<int8_t, 512>(reinterpret_cast<const int8_t *>(scales) + static_cast<size_t>(metadata_block) * 32 * 16);
        // The x4 compensation is already carried by the signed quant bytes.
        metadata_d      = block_load<fp16, 32>(d + metadata_index);
    }

    // K32 subgroup 0, low K16: scales[0]. No min/bias exists in Q6_K.
    // qh was sign-rebased at shuffle time; decoded int8 values are 4*(q-32).
    // A is already divided by four, so d MUST NOT be multiplied by four here.
    {
        simd<int8_t, 32> scale_codes = metadata_packed.template select<32, 1>(0);
        scales_buf                   = metadata_d * simd<fp16, 32>(scale_codes);
    }

    // current low nibble -> tik

    s.template select<16, 2>(0) = scales_buf.template select<16, 1>(0);
    s.template select<16, 2>(1) = s.template select<16, 2>(0);

#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        // Four K2 pairs per word; each byte contains four signed-rebased 2-bit codes.
        simd<uint16_t, 16> high2                  = (qhData.template select<16, 1>(0 + (j / 4) * 32) << (6 - 2 * (j % 4))) & 0xc0c0;
        simd<uint16_t, 16> quant_pair             = ((BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) << 2) & 0x3c3c) | high2;
        // Signed bytes are exactly 4*(q-32), in [-128,124]. No subtraction/bias.
        simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<int8_t>().read();
        BData0_tik.template select<32, 1>(j * 32) = values * s;
    }

    s.template select<16, 2>(0) = scales_buf.template select<16, 1>(16);
    s.template select<16, 2>(1) = s.template select<16, 2>(0);

#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        // Four K2 pairs per word; each byte contains four signed-rebased 2-bit codes.
        simd<uint16_t, 16> high2                  = (qhData.template select<16, 1>(16 + (j / 4) * 32) << (6 - 2 * (j % 4))) & 0xc0c0;
        simd<uint16_t, 16> quant_pair             = ((BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) << 2) & 0x3c3c) | high2;
        // Signed bytes are exactly 4*(q-32), in [-128,124]. No subtraction/bias.
        simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<int8_t>().read();
        BData1_tik.template select<32, 1>(j * 32) = values * s;
    }

    // 跳到 current K32 high16
    localOffsetInput += 16 * 256;

    // B 下一次直接进入下一 K32
    localOffsetWeightX += 4;

    // =====================================================================
    // PIPELINE
    // =====================================================================

    for (uint32_t k32 = 0; k32 < loopNum - 1; ++k32) {
        // ================================================================
        // 1. 当前 K32 high16 -> tok
        // ================================================================

        AData0_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
        AData1_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
        AData2_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
        AData3_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
        AData4_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
        AData5_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
        AData6_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
        AData7_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

        // Current K32 high K16: scales[2*subgroup+1], not the low scale.
        {
            simd<int8_t, 32> scale_codes = metadata_packed.template select<32, 1>(((k32 & 7) * 2 + 1) * 32);
            scales_buf                   = metadata_d * simd<fp16, 32>(scale_codes);
        }

        s.template select<16, 2>(0) = scales_buf.template select<16, 1>(0);
        s.template select<16, 2>(1) = s.template select<16, 2>(0);

#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            // Four K2 pairs per word; each byte contains four signed-rebased 2-bit codes.
            simd<uint16_t, 16> high2                  = (qhData.template select<16, 1>(64 + (j / 4) * 32) << (6 - 2 * (j % 4))) & 0xc0c0;
            simd<uint16_t, 16> quant_pair             = ((BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) >> 2) & 0x3c3c) | high2;
            // Signed bytes are exactly 4*(q-32), in [-128,124]. No subtraction/bias.
            simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<int8_t>().read();
            BData0_tok.template select<32, 1>(j * 32) = values * s;
        }

        s.template select<16, 2>(0) = scales_buf.template select<16, 1>(16);
        s.template select<16, 2>(1) = s.template select<16, 2>(0);

#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            // Four K2 pairs per word; each byte contains four signed-rebased 2-bit codes.
            simd<uint16_t, 16> high2                  = (qhData.template select<16, 1>(80 + (j / 4) * 32) << (6 - 2 * (j % 4))) & 0xc0c0;
            simd<uint16_t, 16> quant_pair             = ((BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) >> 2) & 0x3c3c) | high2;
            // Signed bytes are exactly 4*(q-32), in [-128,124]. No subtraction/bias.
            simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<int8_t>().read();
            BData1_tok.template select<32, 1>(j * 32) = values * s;
        }

        // ================================================================
        // 2. 准备 NEXT K32 metadata
        //
        // 注意：
        // 当前 tok 已经完成 dequant，所以这里可以覆盖 scales_buf。
        // ================================================================

        // Current tok has consumed both qh halves. Reuse the same 256 B buffer.
        // Do not expand NEXT qh until the NEXT tik dequantization below.
        localOffsetQh += 256;
        qhData = block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(weights_high + localOffsetQh));

        const uint32_t next_k32 = k32 + 1;

        const uint32_t next_subgroup = next_k32 & 0x07;

        const uint32_t next_q6k_block = next_k32 >> 3;

        // 跨 K256 才重新加载 metadata
        if (next_subgroup == 0) {
            const uint32_t metadata_block = (output / 32) * blocks_per_row + next_q6k_block;

            const uint32_t metadata_index = metadata_block * 32;

            metadata_packed = block_load<int8_t, 512>(reinterpret_cast<const int8_t *>(scales) + static_cast<size_t>(metadata_block) * 32 * 16);

            metadata_d = block_load<fp16, 32>(d + metadata_index);
        }

        // NEXT K32 low K16: scales[2*next_subgroup].
        {
            simd<int8_t, 32> scale_codes = metadata_packed.template select<32, 1>(next_subgroup * 2 * 32);
            scales_buf                   = metadata_d * simd<fp16, 32>(scale_codes);
        }

        // ================================================================
        // 3. DPAS current tik
        //
        // Load/decode are placed before DPAS; actual overlap requires ISA/timing verification.
        // ================================================================

        CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tik, AData0_tik);
        CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tik, AData1_tik);
        CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tik, AData2_tik);
        CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tik, AData3_tik);
        CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tik, AData4_tik);
        CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tik, AData5_tik);
        CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tik, AData6_tik);
        CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tik, AData7_tik);

        CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tik, AData0_tik);
        CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tik, AData1_tik);
        CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tik, AData2_tik);
        CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tik, AData3_tik);
        CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tik, AData4_tik);
        CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tik, AData5_tik);
        CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tik, AData6_tik);
        CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tik, AData7_tik);

        // ================================================================
        // 4. NEXT K32 low16 -> tik
        // ================================================================

        localOffsetInput += 16 * 256;

        AData0_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
        AData1_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
        AData2_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
        AData3_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
        AData4_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
        AData5_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
        AData6_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
        AData7_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

        BData.template bit_cast_view<uint32_t>() =
            load_2d<uint32_t, 4, 32, 1, true, false>(const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(weights_low)), input_len / 2 - 1, output_len - 1, input_len / 2 - 1, localOffsetWeightX, localOffsetWeightY);

#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64);

            BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 1);

            BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 32);

            BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 32 + 16) = BData.template bit_cast_view<uint16_t>().template select<16, 2>(j * 64 + 33);
        }

        s.template select<16, 2>(0) = scales_buf.template select<16, 1>(0);
        s.template select<16, 2>(1) = s.template select<16, 2>(0);

#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            // Four K2 pairs per word; each byte contains four signed-rebased 2-bit codes.
            simd<uint16_t, 16> high2                  = (qhData.template select<16, 1>(0 + (j / 4) * 32) << (6 - 2 * (j % 4))) & 0xc0c0;
            simd<uint16_t, 16> quant_pair             = ((BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) << 2) & 0x3c3c) | high2;
            // Signed bytes are exactly 4*(q-32), in [-128,124]. No subtraction/bias.
            simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<int8_t>().read();
            BData0_tik.template select<32, 1>(j * 32) = values * s;
        }

        s.template select<16, 2>(0) = scales_buf.template select<16, 1>(16);
        s.template select<16, 2>(1) = s.template select<16, 2>(0);

#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            // Four K2 pairs per word; each byte contains four signed-rebased 2-bit codes.
            simd<uint16_t, 16> high2                  = (qhData.template select<16, 1>(16 + (j / 4) * 32) << (6 - 2 * (j % 4))) & 0xc0c0;
            simd<uint16_t, 16> quant_pair             = ((BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) << 2) & 0x3c3c) | high2;
            // Signed bytes are exactly 4*(q-32), in [-128,124]. No subtraction/bias.
            simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<int8_t>().read();
            BData1_tik.template select<32, 1>(j * 32) = values * s;
        }

        localOffsetInput += 16 * 256;
        localOffsetWeightX += 4;

        // ================================================================
        // 5. DPAS current tok
        // ================================================================

        CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tok, AData0_tok);
        CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tok, AData1_tok);
        CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tok, AData2_tok);
        CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tok, AData3_tok);
        CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tok, AData4_tok);
        CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tok, AData5_tok);
        CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tok, AData6_tok);
        CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tok, AData7_tok);

        CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tok, AData0_tok);
        CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tok, AData1_tok);
        CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tok, AData2_tok);
        CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tok, AData3_tok);
        CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tok, AData4_tok);
        CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tok, AData5_tok);
        CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tok, AData6_tok);
        CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tok, AData7_tok);
    }

    // =====================================================================
    // EPILOGUE
    // 最后一个 K32
    // =====================================================================

    AData0_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
    AData1_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
    AData2_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
    AData3_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
    AData4_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
    AData5_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
    AData6_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
    AData7_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

    // Last K32 high K16 uses scale 15 of the final K256 block.
    {
        simd<int8_t, 32> scale_codes = metadata_packed.template select<32, 1>(15 * 32);
        scales_buf                   = metadata_d * simd<fp16, 32>(scale_codes);
    }

    s.template select<16, 2>(0) = scales_buf.template select<16, 1>(0);
    s.template select<16, 2>(1) = s.template select<16, 2>(0);

#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        // Four K2 pairs per word; each byte contains four signed-rebased 2-bit codes.
        simd<uint16_t, 16> high2                  = (qhData.template select<16, 1>(64 + (j / 4) * 32) << (6 - 2 * (j % 4))) & 0xc0c0;
        simd<uint16_t, 16> quant_pair             = ((BData0.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) >> 2) & 0x3c3c) | high2;
        // Signed bytes are exactly 4*(q-32), in [-128,124]. No subtraction/bias.
        simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<int8_t>().read();
        BData0_tok.template select<32, 1>(j * 32) = values * s;
    }

    s.template select<16, 2>(0) = scales_buf.template select<16, 1>(16);
    s.template select<16, 2>(1) = s.template select<16, 2>(0);

#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        // Four K2 pairs per word; each byte contains four signed-rebased 2-bit codes.
        simd<uint16_t, 16> high2                  = (qhData.template select<16, 1>(80 + (j / 4) * 32) << (6 - 2 * (j % 4))) & 0xc0c0;
        simd<uint16_t, 16> quant_pair             = ((BData1.template bit_cast_view<uint16_t>().template select<16, 1>(j * 16) >> 2) & 0x3c3c) | high2;
        // Signed bytes are exactly 4*(q-32), in [-128,124]. No subtraction/bias.
        simd<fp16, 32>     values                 = quant_pair.template bit_cast_view<int8_t>().read();
        BData1_tok.template select<32, 1>(j * 32) = values * s;
    }

    // final tik
    CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tik, AData0_tik);
    CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tik, AData1_tik);
    CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tik, AData2_tik);
    CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tik, AData3_tik);
    CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tik, AData4_tik);
    CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tik, AData5_tik);
    CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tik, AData6_tik);
    CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tik, AData7_tik);

    CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tik, AData0_tik);
    CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tik, AData1_tik);
    CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tik, AData2_tik);
    CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tik, AData3_tik);
    CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tik, AData4_tik);
    CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tik, AData5_tik);
    CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tik, AData6_tik);
    CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tik, AData7_tik);

    // final tok
    CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tok, AData0_tok);
    CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tok, AData1_tok);
    CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tok, AData2_tok);
    CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tok, AData3_tok);
    CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tok, AData4_tok);
    CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tok, AData5_tok);
    CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tok, AData6_tok);
    CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tok, AData7_tok);

    CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tok, AData0_tok);
    CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tok, AData1_tok);
    CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tok, AData2_tok);
    CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tok, AData3_tok);
    CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tok, AData4_tok);
    CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tok, AData5_tok);
    CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tok, AData6_tok);
    CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tok, AData7_tok);

    // =====================================================================
    // STORE
    // 完全恢复 Q4_1 output mapping
    // =====================================================================

    uint32_t output_x = h * 256 + hh * 32;

    uint32_t output_y = v * 256 + vv * 64;

    float * write_buffer = outputs;

    uint32_t surface_height = token_len;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData00);

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData01);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData10);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData11);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData20);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData21);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData30);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData31);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData40);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData41);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData50);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData51);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData60);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData61);

    output_y += 8;

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x, output_y, CData70);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surface_height - 1, output_len * sizeof(float) - 1, output_x + 16, output_y, CData71);
}

struct gemm_q6k_kernel {
    const fp16 *    inputs;
    const uint8_t * weights_low;
    const uint8_t * weights_high;
    const int8_t *  scales;
    const fp16 *    d;
    float *         outputs;
    uint32_t        token_len;
    uint32_t        input_len;
    uint32_t        output_len;
    float *         scratch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
        };
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL { gemm_q6k_xmx16(inputs, weights_low, weights_high, scales, d, outputs, token_len, input_len, output_len, scratch, item); }
};

ESIMD_INLINE void gemm_q41_xmx16(fp16 * inputs, uint8_t * weights, fp16 * scales, fp16 * zps, float * outputs, uint32_t token_len, uint32_t input_len, uint32_t output_len, float * scratch, nd_item<2> & ndi) {
    //slm_init(256 * 128 * sizeof(fp16) * 2);
    constexpr uint32_t slmOffsetScale = 0;
    constexpr uint32_t slmOffsetZps   = 256 * 128 * sizeof(fp16);
    const uint32_t     localRange     = 32;

    float * debug = outputs + token_len * output_len;

    int h             = ndi.get_group(0);      // output_len / 256
    int v             = ndi.get_group(1);      // token_len / 256
    int localLinearId = ndi.get_local_linear_id();
    int hh            = localLinearId & 0x07;  // / 8  256/32 = 8 个 tile  vv
    int vv            = localLinearId >> 3;    // % 8 01234567

    if (v * 256 + vv * 64 >= token_len) {
        return;
    }

    uint32_t globalOffsetInput  = v * 256 * input_len;  // 当前 work group 起始 token 地址
    // uint32_t globalOffsetWeight = h * 256 * input_len; // 当前 work group 起始 weight 地址 weight权重 ne[input len] [outpu len]
    uint32_t globalOffsetOutput = 256 * v * output_len + 256 * h;    // 当前 work group 起始输出地址 第 v *256 token的, 第 h * 256 output的输出地址

    uint32_t localOffsetInput   = globalOffsetInput + vv * 64 * 16;  // 线程分成8组 64*8=256个token, 每个token 16个元素，具体参考 input shuffle，  vv*64 即代表 当前256token中的起始位置
    uint32_t localOffsetWeightY = h * 256 + hh * 32;
    uint32_t localOffsetWeightX = 0;

    uint32_t loopStep = 32;
    uint32_t loopNum  = input_len / loopStep;

    uint32_t scaleOffset = (h * 256 + hh * 32) * input_len / 32;

    simd<fp16, 32> scales_buf;
    simd<fp16, 32> zps_buf;

    simd<fp16, 128> AData0_tik;
    simd<fp16, 128> AData1_tik;
    simd<fp16, 128> AData2_tik;
    simd<fp16, 128> AData3_tik;
    simd<fp16, 128> AData4_tik;
    simd<fp16, 128> AData5_tik;
    simd<fp16, 128> AData6_tik;
    simd<fp16, 128> AData7_tik;

    simd<uint8_t, 512> BData;
    simd<uint8_t, 256> BData0;
    simd<uint8_t, 256> BData1;

    simd<fp16, 256> BData0_tik;
    simd<fp16, 256> BData1_tik;

    simd<fp16, 128> AData0_tok;
    simd<fp16, 128> AData1_tok;
    simd<fp16, 128> AData2_tok;
    simd<fp16, 128> AData3_tok;
    simd<fp16, 128> AData4_tok;
    simd<fp16, 128> AData5_tok;
    simd<fp16, 128> AData6_tok;
    simd<fp16, 128> AData7_tok;

    simd<fp16, 256> BData0_tok;
    simd<fp16, 256> BData1_tok;

    simd<float, 128> CData00 = 0.0;
    simd<float, 128> CData10 = 0.0;
    simd<float, 128> CData20 = 0.0;
    simd<float, 128> CData30 = 0.0;
    simd<float, 128> CData40 = 0.0;
    simd<float, 128> CData50 = 0.0;
    simd<float, 128> CData60 = 0.0;
    simd<float, 128> CData70 = 0.0;

    simd<float, 128> CData01 = 0.0;
    simd<float, 128> CData11 = 0.0;
    simd<float, 128> CData21 = 0.0;
    simd<float, 128> CData31 = 0.0;
    simd<float, 128> CData41 = 0.0;
    simd<float, 128> CData51 = 0.0;
    simd<float, 128> CData61 = 0.0;
    simd<float, 128> CData71 = 0.0;

    AData0_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
    AData1_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
    AData2_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
    AData3_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
    AData4_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
    AData5_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
    AData6_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
    AData7_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

    // 每次加载 4个uint32 元素，即 4*4*8/4 = 32个4bit weight 32行 ， 此处进行了转置， 所以结果是按照列方向走32步 取第一个uint32，再回到第一行取第2个uint32， 直到取完4个uint32
    BData.bit_cast_view<uint32_t>() = load_2d<uint32_t, 4, 32, 1, true, false>((uint32_t *) weights, input_len / 2 - 1, output_len - 1, input_len / 2 - 1, localOffsetWeightX, localOffsetWeightY);

    scales_buf = block_load<fp16, 32>(scales + scaleOffset);  // load_2d 加载了32行，所以 此处加载32个，具体参考 shuffle_weights
    zps_buf    = block_load<fp16, 32>(zps + scaleOffset);

    scales_buf *= 4;
    zps_buf *= 4;
    // q41 布局 qs[0] = [q16 | q0] qs[1] = [q17 | q1]，由于 BDdata进行了转置
    // 即 布局为 4*32,  4为4个uint32_t， 共4行，32为32列，
    // [qs[0]|qs[1]|qs[2]|qs[3]], ..., 4行32列，  转为int16后 32列变成 64列
    // [qs[4]|qs[5]|qs[6]|qs[7]], ...,
#pragma unroll
    for (int j = 0; j < 4; j++) {
        BData0.bit_cast_view<uint16_t>().select<16, 1>(j * 2 * 16)      = BData.bit_cast_view<uint16_t>().select<16, 2>(j * 2 * 32);      // [qs[0]|qs[1]   qs[0]qs[1] 间隔1个 16row的 qs[0]qs[1]
        BData0.bit_cast_view<uint16_t>().select<16, 1>(j * 2 * 16 + 16) = BData.bit_cast_view<uint16_t>().select<16, 2>(j * 2 * 32 + 1);  // [qs[2]|qs[3]   qs[2]qs[3] 间隔1个 16 row的 qs[2]qs[3]
        BData1.bit_cast_view<uint16_t>().select<16, 1>(j * 2 * 16)      = BData.bit_cast_view<uint16_t>().select<16, 2>(j * 2 * 32 + 32);
        BData1.bit_cast_view<uint16_t>().select<16, 1>(j * 2 * 16 + 16) = BData.bit_cast_view<uint16_t>().select<16, 2>(j * 2 * 32 + 32 + 1);
    }

    localOffsetInput += 16 * 256;
    localOffsetWeightX += 4;  // 4个 uint32 元素 即 4*4*8/4 = 32个 4bit weight
    scaleOffset += 32;

    BData0_tik = BData0 & 0x0f;  // 取 低 4 bit
    BData1_tik = BData1 & 0x0f;  //

    simd<fp16, 32> s;
    simd<fp16, 32> z;

    s.select<16, 2>(0) = scales_buf.select<16, 1>(0);
    s.select<16, 2>(1) = s.select<16, 2>(0);
    z.select<16, 2>(0) = zps_buf.select<16, 1>(0);
    z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        BData0_tik.select<32, 1>(j * 32) = BData0_tik.select<32, 1>(j * 32) * s + z;
    }

    s.select<16, 2>(0) = scales_buf.select<16, 1>(16);
    s.select<16, 2>(1) = s.select<16, 2>(0);
    z.select<16, 2>(0) = zps_buf.select<16, 1>(16);
    z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        BData1_tik.select<32, 1>(j * 32) = BData1_tik.select<32, 1>(j * 32) * s + z;
    }

    for (int i = 0; i < loopNum - 1; i++) {
        AData0_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
        AData1_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
        AData2_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
        AData3_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
        AData4_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
        AData5_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
        AData6_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
        AData7_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

        BData0_tok = BData0 >> 4;
        BData1_tok = BData1 >> 4;

        s.select<16, 2>(0) = scales_buf.select<16, 1>(0);
        s.select<16, 2>(1) = s.select<16, 2>(0);
        z.select<16, 2>(0) = zps_buf.select<16, 1>(0);
        z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            BData0_tok.select<32, 1>(j * 32) = BData0_tok.select<32, 1>(j * 32) * s + z;
        }

        s.select<16, 2>(0) = scales_buf.select<16, 1>(16);
        s.select<16, 2>(1) = s.select<16, 2>(0);
        z.select<16, 2>(0) = zps_buf.select<16, 1>(16);
        z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            BData1_tok.select<32, 1>(j * 32) = BData1_tok.select<32, 1>(j * 32) * s + z;
        }

        scales_buf = block_load<fp16, 32>(scales + scaleOffset);
        zps_buf    = block_load<fp16, 32>(zps + scaleOffset);

        scales_buf *= 4;
        zps_buf *= 4;

        CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tik, AData0_tik);
        CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tik, AData1_tik);
        CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tik, AData2_tik);
        CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tik, AData3_tik);
        CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tik, AData4_tik);
        CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tik, AData5_tik);
        CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tik, AData6_tik);
        CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tik, AData7_tik);

        CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tik, AData0_tik);
        CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tik, AData1_tik);
        CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tik, AData2_tik);
        CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tik, AData3_tik);
        CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tik, AData4_tik);
        CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tik, AData5_tik);
        CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tik, AData6_tik);
        CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tik, AData7_tik);

        localOffsetInput += 16 * 256;

        AData0_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
        AData1_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
        AData2_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
        AData3_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
        AData4_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
        AData5_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
        AData6_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
        AData7_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

        BData.bit_cast_view<uint32_t>() = load_2d<uint32_t, 4, 32, 1, true, false>((uint32_t *) weights, input_len / 2 - 1, output_len - 1, input_len / 2 - 1, localOffsetWeightX, localOffsetWeightY);

#pragma unroll
        for (int j = 0; j < 4; j++) {
            BData0.bit_cast_view<uint16_t>().select<16, 1>(j * 2 * 16)      = BData.bit_cast_view<uint16_t>().select<16, 2>(j * 2 * 32);
            BData0.bit_cast_view<uint16_t>().select<16, 1>(j * 2 * 16 + 16) = BData.bit_cast_view<uint16_t>().select<16, 2>(j * 2 * 32 + 1);
            BData1.bit_cast_view<uint16_t>().select<16, 1>(j * 2 * 16)      = BData.bit_cast_view<uint16_t>().select<16, 2>(j * 2 * 32 + 32);
            BData1.bit_cast_view<uint16_t>().select<16, 1>(j * 2 * 16 + 16) = BData.bit_cast_view<uint16_t>().select<16, 2>(j * 2 * 32 + 32 + 1);
        }

        localOffsetInput += 16 * 256;
        localOffsetWeightX += 4;  // 每次移动4个 uint32_t
        scaleOffset += 32;

        BData0_tik         = BData0 & 0x0f;
        BData1_tik         = BData1 & 0x0f;
        s.select<16, 2>(0) = scales_buf.select<16, 1>(0);
        s.select<16, 2>(1) = s.select<16, 2>(0);
        z.select<16, 2>(0) = zps_buf.select<16, 1>(0);
        z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            BData0_tik.select<32, 1>(j * 32) = BData0_tik.select<32, 1>(j * 32) * s + z;
        }

        s.select<16, 2>(0) = scales_buf.select<16, 1>(16);
        s.select<16, 2>(1) = s.select<16, 2>(0);
        z.select<16, 2>(0) = zps_buf.select<16, 1>(16);
        z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            BData1_tik.select<32, 1>(j * 32) = BData1_tik.select<32, 1>(j * 32) * s + z;
        }

        CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tok, AData0_tok);
        CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tok, AData1_tok);
        CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tok, AData2_tok);
        CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tok, AData3_tok);
        CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tok, AData4_tok);
        CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tok, AData5_tok);
        CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tok, AData6_tok);
        CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tok, AData7_tok);

        CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tok, AData0_tok);
        CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tok, AData1_tok);
        CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tok, AData2_tok);
        CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tok, AData3_tok);
        CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tok, AData4_tok);
        CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tok, AData5_tok);
        CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tok, AData6_tok);
        CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tok, AData7_tok);
    }

    AData0_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
    AData1_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
    AData2_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
    AData3_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
    AData4_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
    AData5_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
    AData6_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
    AData7_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

    BData0_tok = BData0 >> 4;
    BData1_tok = BData1 >> 4;

    s.select<16, 2>(0) = scales_buf.select<16, 1>(0);
    s.select<16, 2>(1) = s.select<16, 2>(0);
    z.select<16, 2>(0) = zps_buf.select<16, 1>(0);
    z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        BData0_tok.select<32, 1>(j * 32) = BData0_tok.select<32, 1>(j * 32) * s + z;
    }

    s.select<16, 2>(0) = scales_buf.select<16, 1>(16);
    s.select<16, 2>(1) = s.select<16, 2>(0);
    z.select<16, 2>(0) = zps_buf.select<16, 1>(16);
    z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        BData1_tok.select<32, 1>(j * 32) = BData1_tok.select<32, 1>(j * 32) * s + z;
    }
    CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tik, AData0_tik);
    CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tik, AData1_tik);
    CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tik, AData2_tik);
    CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tik, AData3_tik);
    CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tik, AData4_tik);
    CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tik, AData5_tik);
    CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tik, AData6_tik);
    CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tik, AData7_tik);

    CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tik, AData0_tik);
    CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tik, AData1_tik);
    CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tik, AData2_tik);
    CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tik, AData3_tik);
    CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tik, AData4_tik);
    CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tik, AData5_tik);
    CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tik, AData6_tik);
    CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tik, AData7_tik);

    CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tok, AData0_tok);
    CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tok, AData1_tok);
    CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tok, AData2_tok);
    CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tok, AData3_tok);
    CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tok, AData4_tok);
    CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tok, AData5_tok);
    CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tok, AData6_tok);
    CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tok, AData7_tok);

    CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tok, AData0_tok);
    CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tok, AData1_tok);
    CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tok, AData2_tok);
    CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tok, AData3_tok);
    CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tok, AData4_tok);
    CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tok, AData5_tok);
    CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tok, AData6_tok);
    CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tok, AData7_tok);

    uint32_t localOutputOffsetX = h * 256 + hh * 32;
    uint32_t localOutputOffsetY = v * 256 + vv * 64;

    float *  write_buffer  = outputs;
    uint32_t surfaceHeight = token_len;

    if (v * 256 + vv * 64 + 64 > token_len) {
        write_buffer       = scratch;
        localOutputOffsetY = 0;
        surfaceHeight      = 64;
    }

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData00);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData01);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData10);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData11);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData20);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData21);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData30);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData31);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData40);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData41);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData50);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData51);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData60);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData61);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData70);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData71);
}

ESIMD_INLINE void gemm_q41_xmx16_L5(fp16 * inputs, uint8_t * weights, fp16 * scales, fp16 * zps, float * outputs, uint32_t token_len, uint32_t input_len, uint32_t output_len, float * scratch, nd_item<2> & ndi) {
    //slm_init(256 * 128 * sizeof(fp16) * 2);
    constexpr uint32_t slmOffsetScale = 0;
    constexpr uint32_t slmOffsetZps   = 256 * 128 * sizeof(fp16);
    const uint32_t     localRange     = 32;

    float * debug = outputs + token_len * output_len;

    int h             = ndi.get_group(0);
    int v             = ndi.get_group(1);
    int localLinearId = ndi.get_local_linear_id();
    int hh            = localLinearId & 0x07;
    int vv            = localLinearId >> 3;

    if (v * 256 + vv * 64 >= token_len) {
        return;
    }

    uint32_t globalOffsetInput  = v * 256 * input_len;
    uint32_t globalOffsetWeight = h * 256 * input_len;
    uint32_t globalOffsetOutput = 256 * v * output_len + 256 * h;

    uint32_t localOffsetInput   = globalOffsetInput + vv * 64 * 16;
    uint32_t localOffsetWeight0 = (globalOffsetWeight + hh * 32 * input_len) / 2;
    uint32_t localOffsetWeight1 = localOffsetWeight0 + 16 * input_len / 2;

    uint32_t loopStep = 32;
    uint32_t loopNum  = input_len / loopStep;

    uint32_t scaleOffset = h * 256 + hh * 32;

    simd<fp16, 32> scales_buf;
    simd<fp16, 32> zps_buf;

    simd<fp16, 128> AData0_tik;
    simd<fp16, 128> AData1_tik;
    simd<fp16, 128> AData2_tik;
    simd<fp16, 128> AData3_tik;
    simd<fp16, 128> AData4_tik;
    simd<fp16, 128> AData5_tik;
    simd<fp16, 128> AData6_tik;
    simd<fp16, 128> AData7_tik;

    simd<uint8_t, 256> BData0;
    simd<uint8_t, 256> BData1;

    simd<fp16, 256> BData0_tik;
    simd<fp16, 256> BData1_tik;

    simd<fp16, 128> AData0_tok;
    simd<fp16, 128> AData1_tok;
    simd<fp16, 128> AData2_tok;
    simd<fp16, 128> AData3_tok;
    simd<fp16, 128> AData4_tok;
    simd<fp16, 128> AData5_tok;
    simd<fp16, 128> AData6_tok;
    simd<fp16, 128> AData7_tok;

    simd<fp16, 256> BData0_tok;
    simd<fp16, 256> BData1_tok;

    simd<float, 128> CData00 = 0.0;
    simd<float, 128> CData10 = 0.0;
    simd<float, 128> CData20 = 0.0;
    simd<float, 128> CData30 = 0.0;
    simd<float, 128> CData40 = 0.0;
    simd<float, 128> CData50 = 0.0;
    simd<float, 128> CData60 = 0.0;
    simd<float, 128> CData70 = 0.0;

    simd<float, 128> CData01 = 0.0;
    simd<float, 128> CData11 = 0.0;
    simd<float, 128> CData21 = 0.0;
    simd<float, 128> CData31 = 0.0;
    simd<float, 128> CData41 = 0.0;
    simd<float, 128> CData51 = 0.0;
    simd<float, 128> CData61 = 0.0;
    simd<float, 128> CData71 = 0.0;

    AData0_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
    AData1_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
    AData2_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
    AData3_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
    AData4_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
    AData5_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
    AData6_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
    AData7_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

    BData0 = block_load<uint8_t, 256>(weights + localOffsetWeight0);
    BData1 = block_load<uint8_t, 256>(weights + localOffsetWeight1);

    scales_buf = block_load<fp16, 32>(scales + scaleOffset);
    zps_buf    = block_load<fp16, 32>(zps + scaleOffset);

    scales_buf *= 4;
    zps_buf *= 4;

    localOffsetWeight0 += 16 * 16;
    localOffsetWeight1 += 16 * 16;
    localOffsetInput += 16 * 256;
    scaleOffset += output_len;

    BData0_tik = BData0 & 0x0f;
    BData1_tik = BData1 & 0x0f;

    simd<fp16, 32> s;
    simd<fp16, 32> z;

    s.select<16, 2>(0) = scales_buf.select<16, 1>(0);
    s.select<16, 2>(1) = s.select<16, 2>(0);
    z.select<16, 2>(0) = zps_buf.select<16, 1>(0);
    z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        BData0_tik.select<32, 1>(j * 32) = BData0_tik.select<32, 1>(j * 32) * s + z;
    }

    s.select<16, 2>(0) = scales_buf.select<16, 1>(16);
    s.select<16, 2>(1) = s.select<16, 2>(0);
    z.select<16, 2>(0) = zps_buf.select<16, 1>(16);
    z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        BData1_tik.select<32, 1>(j * 32) = BData1_tik.select<32, 1>(j * 32) * s + z;
    }

    // if (h == 0 && v == 0 && hh == 1 && vv == 0)
    // {
    //     block_store<uint8_t, 512>((uint8_t *)debug, BData);
    // }
    for (int i = 0; i < loopNum - 1; i++) {
        AData0_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
        AData1_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
        AData2_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
        AData3_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
        AData4_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
        AData5_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
        AData6_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
        AData7_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

        BData0_tok = BData0 >> 4;
        BData1_tok = BData1 >> 4;

        s.select<16, 2>(0) = scales_buf.select<16, 1>(0);
        s.select<16, 2>(1) = s.select<16, 2>(0);
        z.select<16, 2>(0) = zps_buf.select<16, 1>(0);
        z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            BData0_tok.select<32, 1>(j * 32) = BData0_tok.select<32, 1>(j * 32) * s + z;
        }

        s.select<16, 2>(0) = scales_buf.select<16, 1>(16);
        s.select<16, 2>(1) = s.select<16, 2>(0);
        z.select<16, 2>(0) = zps_buf.select<16, 1>(16);
        z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            BData1_tok.select<32, 1>(j * 32) = BData1_tok.select<32, 1>(j * 32) * s + z;
        }

        //scales_buf = slm_block_load<fp16, 32>(slmOffsetScale + scaleOffset);
        scales_buf = block_load<fp16, 32>(scales + scaleOffset);
        zps_buf    = block_load<fp16, 32>(zps + scaleOffset);

        scales_buf *= 4;
        zps_buf *= 4;

        localOffsetInput += 16 * 256;

        CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tik, AData0_tik);
        CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tik, AData1_tik);
        CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tik, AData2_tik);
        CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tik, AData3_tik);
        CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tik, AData4_tik);
        CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tik, AData5_tik);
        CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tik, AData6_tik);
        CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tik, AData7_tik);

        CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tik, AData0_tik);
        CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tik, AData1_tik);
        CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tik, AData2_tik);
        CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tik, AData3_tik);
        CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tik, AData4_tik);
        CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tik, AData5_tik);
        CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tik, AData6_tik);
        CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tik, AData7_tik);

        AData0_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
        AData1_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
        AData2_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
        AData3_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
        AData4_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
        AData5_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
        AData6_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
        AData7_tik = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

        BData0 = block_load<uint8_t, 256>(weights + localOffsetWeight0);
        BData1 = block_load<uint8_t, 256>(weights + localOffsetWeight1);

        localOffsetWeight0 += 16 * 16;
        localOffsetWeight1 += 16 * 16;
        localOffsetInput += 16 * 256;
        scaleOffset += output_len;

        BData0_tik         = BData0 & 0x0f;
        BData1_tik         = BData1 & 0x0f;
        s.select<16, 2>(0) = scales_buf.select<16, 1>(0);
        s.select<16, 2>(1) = s.select<16, 2>(0);
        z.select<16, 2>(0) = zps_buf.select<16, 1>(0);
        z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            BData0_tik.select<32, 1>(j * 32) = BData0_tik.select<32, 1>(j * 32) * s + z;
        }

        s.select<16, 2>(0) = scales_buf.select<16, 1>(16);
        s.select<16, 2>(1) = s.select<16, 2>(0);
        z.select<16, 2>(0) = zps_buf.select<16, 1>(16);
        z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            BData1_tik.select<32, 1>(j * 32) = BData1_tik.select<32, 1>(j * 32) * s + z;
        }

        CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tok, AData0_tok);
        CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tok, AData1_tok);
        CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tok, AData2_tok);
        CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tok, AData3_tok);
        CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tok, AData4_tok);
        CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tok, AData5_tok);
        CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tok, AData6_tok);
        CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tok, AData7_tok);

        CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tok, AData0_tok);
        CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tok, AData1_tok);
        CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tok, AData2_tok);
        CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tok, AData3_tok);
        CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tok, AData4_tok);
        CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tok, AData5_tok);
        CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tok, AData6_tok);
        CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tok, AData7_tok);
    }

    AData0_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 0);
    AData1_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 1);
    AData2_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 2);
    AData3_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 3);
    AData4_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 4);
    AData5_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 5);
    AData6_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 6);
    AData7_tok = block_load<fp16, 128>(inputs + localOffsetInput + 128 * 7);

    BData0_tok = BData0 >> 4;
    BData1_tok = BData1 >> 4;

    s.select<16, 2>(0) = scales_buf.select<16, 1>(0);
    s.select<16, 2>(1) = s.select<16, 2>(0);
    z.select<16, 2>(0) = zps_buf.select<16, 1>(0);
    z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        BData0_tok.select<32, 1>(j * 32) = BData0_tok.select<32, 1>(j * 32) * s + z;
    }

    s.select<16, 2>(0) = scales_buf.select<16, 1>(16);
    s.select<16, 2>(1) = s.select<16, 2>(0);
    z.select<16, 2>(0) = zps_buf.select<16, 1>(16);
    z.select<16, 2>(1) = z.select<16, 2>(0);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        BData1_tok.select<32, 1>(j * 32) = BData1_tok.select<32, 1>(j * 32) * s + z;
    }
    localOffsetInput += 16 * 256;

    CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tik, AData0_tik);
    CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tik, AData1_tik);
    CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tik, AData2_tik);
    CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tik, AData3_tik);
    CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tik, AData4_tik);
    CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tik, AData5_tik);
    CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tik, AData6_tik);
    CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tik, AData7_tik);

    CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tik, AData0_tik);
    CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tik, AData1_tik);
    CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tik, AData2_tik);
    CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tik, AData3_tik);
    CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tik, AData4_tik);
    CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tik, AData5_tik);
    CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tik, AData6_tik);
    CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tik, AData7_tik);

    CData00 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData00, BData0_tok, AData0_tok);
    CData10 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData10, BData0_tok, AData1_tok);
    CData20 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData20, BData0_tok, AData2_tok);
    CData30 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData30, BData0_tok, AData3_tok);
    CData40 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData40, BData0_tok, AData4_tok);
    CData50 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData50, BData0_tok, AData5_tok);
    CData60 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData60, BData0_tok, AData6_tok);
    CData70 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData70, BData0_tok, AData7_tok);

    CData01 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData01, BData1_tok, AData0_tok);
    CData11 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData11, BData1_tok, AData1_tok);
    CData21 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData21, BData1_tok, AData2_tok);
    CData31 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData31, BData1_tok, AData3_tok);
    CData41 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData41, BData1_tok, AData4_tok);
    CData51 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData51, BData1_tok, AData5_tok);
    CData61 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData61, BData1_tok, AData6_tok);
    CData71 = xmx::dpas<8, 8, float, float, fp16, fp16>(CData71, BData1_tok, AData7_tok);

    uint32_t localOutputOffsetX = h * 256 + hh * 32;
    uint32_t localOutputOffsetY = v * 256 + vv * 64;

    float *  write_buffer  = outputs;
    uint32_t surfaceHeight = token_len;

    if (v * 256 + vv * 64 + 64 > token_len) {
        write_buffer       = scratch;
        localOutputOffsetY = 0;
        surfaceHeight      = 64;
    }

    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData00);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData01);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData10);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData11);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData20);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData21);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData30);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData31);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData40);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData41);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData50);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData51);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData60);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData61);
    localOutputOffsetY += 8;
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX, localOutputOffsetY, CData70);
    store_2d<float, 16, 8>(write_buffer, output_len * sizeof(float) - 1, surfaceHeight, output_len * sizeof(float) - 1, localOutputOffsetX + 16, localOutputOffsetY, CData71);
}

struct gemm_q41_xmx16_kernel {
    fp16 *    inputs;
    uint8_t * weights;
    fp16 *    scales;
    fp16 *    zps;
    float *   outputs;
    uint32_t  token_len;
    uint32_t  input_len;
    uint32_t  output_len;
    float *   scratch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
        };
    }

    void operator()(nd_item<2> ndi) const SYCL_ESIMD_KERNEL { gemm_q41_xmx16(inputs, weights, scales, zps, outputs, token_len, input_len, output_len, scratch, ndi); }
};

template <uint32_t Batch> ESIMD_INLINE void gemv_q4k_aos(const float * inputs, const block_q4_K * weights, float * outputs, uint32_t input_len, uint32_t output_len, uint32_t output_begin, uint32_t output_count, nd_item<1> item) {
    const uint32_t output_in_slice = item.get_global_id(0);
    if (output_in_slice >= output_count) {
        return;
    }

    const uint32_t     output         = output_begin + output_in_slice;
    const uint32_t     blocks_per_row = input_len / q4k_block_size;
    simd<float, Batch> result         = 0.0f;
    for (uint32_t block = 0; block < blocks_per_row; ++block) {
        const block_q4_K *             weight        = weights + static_cast<size_t>(output) * blocks_per_row + block;
        simd<uint8_t, 16>              metadata      = block_load<uint8_t, 16>(weight->scales);
        simd<uint8_t, q4k_scale_bytes> packed_scales = metadata.template select<q4k_scale_bytes, 1>(0);
        const float                    block_d       = reinterpret_cast<const fp16 *>(&weight->data.d)[0];
        const float                    block_dmin    = reinterpret_cast<const fp16 *>(&weight->data.dmin)[0];

#pragma unroll
        for (uint32_t group = 0; group < 8; ++group) {
            const uint32_t          input_offset = block * q4k_block_size + group * 32;
            const simd<uint8_t, 32> packed       = block_load<uint8_t, 32>(weight->qs + group / 2 * 32);
            const simd<float, 32>   values       = group % 2 == 0 ? packed & 0x0f : packed >> 4;
            const uint8_t           scale_code   = group < 4 ? packed_scales[group] & 0x3f : (packed_scales[group + 4] & 0x0f) | ((packed_scales[group - 4] >> 6) << 4);
            const uint8_t           min_code     = group < 4 ? packed_scales[group + 4] & 0x3f : (packed_scales[group + 4] >> 4) | ((packed_scales[group] >> 6) << 4);
            const float             scale        = block_d * scale_code;
            const float             bias         = -block_dmin * min_code;

#pragma unroll
            for (uint32_t batch = 0; batch < Batch; ++batch) {
                const simd<float, 32> activation = block_load<float, 32>(inputs + batch * input_len + input_offset);
                simd<float, 32>       product    = (values * scale + bias) * activation;
                product.template select<16, 1>(0) += product.template select<16, 1>(16);
                product.template select<8, 1>(0) += product.template select<8, 1>(8);
                product.template select<4, 1>(0) += product.template select<4, 1>(4);
                product.template select<2, 1>(0) += product.template select<2, 1>(2);
                result[batch] += product[0] + product[1];
            }
        }
    }

#pragma unroll
    for (uint32_t batch = 0; batch < Batch; ++batch) {
        outputs[batch * output_len + output] = result[batch];
    }
}

template <uint32_t Batch, uint32_t SplitK, uint32_t SplitN, bool CoalescedMetadata = false, bool Block2DWeights = false>
ESIMD_INLINE void
gemv_q4k_split(const float * inputs, const uint8_t * weights, const uint8_t * scales, const fp16 * d, const fp16 * dmin, float * outputs, uint32_t input_len, uint32_t output_len, sycl::nd_item<1> item, uint32_t output_group) {
    constexpr uint32_t outputs_per_tile    = 16;
    constexpr uint32_t output_tiles_per_wg = SplitN / outputs_per_tile;
    constexpr uint32_t local_range         = output_tiles_per_wg * SplitK;
    static_assert(SplitN % outputs_per_tile == 0);
    static_assert(SplitK >= Batch);

    const uint32_t local_id       = item.get_local_id(0);
    const uint32_t output_tile    = local_id / SplitK;
    const uint32_t split_id       = local_id % SplitK;
    const uint32_t output         = output_group * SplitN + output_tile * outputs_per_tile;
    const uint32_t metadata_half  = (output / outputs_per_tile) & 1;
    const uint32_t blocks_per_row = input_len / q4k_block_size;
    if constexpr (SplitK > 1) {
        slm_init(local_range * Batch * outputs_per_tile * sizeof(float));
    }

    simd<float, Batch * outputs_per_tile> result = 0.0f;
    for (uint32_t block = split_id; block < blocks_per_row; block += SplitK) {
        const uint32_t                                    metadata_block = (output / 32) * blocks_per_row + block;
        simd<uint8_t, q4k_scale_bytes * outputs_per_tile> metadata_packed;
        if constexpr (CoalescedMetadata) {
            simd<uint8_t, q4k_scale_bytes * 32> metadata = block_load<uint8_t, q4k_scale_bytes * 32>(scales + metadata_block * q4k_scale_bytes * 32);
#pragma unroll
            for (uint32_t byte = 0; byte < q4k_scale_bytes; ++byte) {
                metadata_packed.template select<outputs_per_tile, 1>(byte * outputs_per_tile) = metadata.template select<outputs_per_tile, 1>(byte * 32 + metadata_half * outputs_per_tile);
            }
        } else {
#pragma unroll
            for (uint32_t byte = 0; byte < q4k_scale_bytes; ++byte) {
                metadata_packed.template select<outputs_per_tile, 1>(byte * outputs_per_tile) = block_load<uint8_t, outputs_per_tile>(scales + (metadata_block * q4k_scale_bytes + byte) * 32 + metadata_half * outputs_per_tile);
            }
        }
        const simd<fp16, outputs_per_tile> metadata_d    = block_load<fp16, outputs_per_tile>(d + metadata_block * 32 + metadata_half * outputs_per_tile);
        const simd<fp16, outputs_per_tile> metadata_dmin = block_load<fp16, outputs_per_tile>(dmin + metadata_block * 32 + metadata_half * outputs_per_tile);

#pragma unroll
        for (uint32_t group = 0; group < 8; ++group) {
            simd<uint32_t, outputs_per_tile> weight_offsets(0, 1);
            weight_offsets *= input_len / 2;
            weight_offsets += output * blocks_per_row * q4k_value_bytes + block * q4k_value_bytes + group * 16;
            simd<uint8_t, 256> packed_weights;
            if constexpr (Block2DWeights) {
                packed_weights.template bit_cast_view<uint32_t>() = load_2d<uint32_t, 4, 16, 1, true, false>(
                    const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(weights)), input_len / 2 - 1, output_len - 1, input_len / 2 - 1, block * 32 + group * 4, output);
            } else {
                packed_weights.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 4, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, outputs_per_tile, uint32_t>(
                    reinterpret_cast<const uint32_t *>(weights), weight_offsets);
            }

            simd<uint8_t, 256> shuffled_weights;
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) {
                shuffled_weights.template bit_cast_view<uint16_t>().template select<16, 1>(32 * k)      = packed_weights.template bit_cast_view<uint16_t>().template select<16, 2>(32 * k);
                shuffled_weights.template bit_cast_view<uint16_t>().template select<16, 1>(32 * k + 16) = packed_weights.template bit_cast_view<uint16_t>().template select<16, 2>(32 * k + 1);
            }

            simd<uint8_t, outputs_per_tile> scale_codes;
            simd<uint8_t, outputs_per_tile> min_codes;
            if (group < 4) {
                scale_codes = metadata_packed.template select<outputs_per_tile, 1>(group * outputs_per_tile) & 0x3f;
                min_codes   = metadata_packed.template select<outputs_per_tile, 1>((group + 4) * outputs_per_tile) & 0x3f;
            } else {
                scale_codes = (metadata_packed.template select<outputs_per_tile, 1>((group + 4) * outputs_per_tile) & 0x0f) | ((metadata_packed.template select<outputs_per_tile, 1>((group - 4) * outputs_per_tile) >> 6) << 4);
                min_codes   = (metadata_packed.template select<outputs_per_tile, 1>((group + 4) * outputs_per_tile) >> 4) | ((metadata_packed.template select<outputs_per_tile, 1>(group * outputs_per_tile) >> 6) << 4);
            }

            const simd<fp16, outputs_per_tile> group_scales = metadata_d * simd<fp16, outputs_per_tile>(scale_codes);
            const simd<fp16, outputs_per_tile> group_biases = metadata_dmin * simd<fp16, outputs_per_tile>(min_codes) * fp16(-1.0f);
            simd<fp16, 256>                    weight_low   = shuffled_weights & 0x0f;
            simd<fp16, 256>                    weight_high  = shuffled_weights >> 4;
            simd<fp16, 32>                     expanded_scales;
            simd<fp16, 32>                     expanded_biases;
            expanded_scales.template select<16, 2>(0) = group_scales;
            expanded_scales.template select<16, 2>(1) = group_scales;
            expanded_biases.template select<16, 2>(0) = group_biases;
            expanded_biases.template select<16, 2>(1) = group_biases;
#pragma unroll
            for (uint32_t k = 0; k < 8; ++k) {
                weight_low.template select<32, 1>(k * 32)  = weight_low.template select<32, 1>(k * 32) * expanded_scales + expanded_biases;
                weight_high.template select<32, 1>(k * 32) = weight_high.template select<32, 1>(k * 32) * expanded_scales + expanded_biases;
            }

            simd<fp16, Batch * outputs_per_tile> activation_low;
            simd<fp16, Batch * outputs_per_tile> activation_high;
            const uint32_t                       input_offset = block * q4k_block_size + group * 32;
#pragma unroll
            for (uint32_t batch = 0; batch < Batch; ++batch) {
                activation_low.template select<outputs_per_tile, 1>(batch * outputs_per_tile)  = block_load<float, outputs_per_tile>(inputs + batch * input_len + input_offset);
                activation_high.template select<outputs_per_tile, 1>(batch * outputs_per_tile) = block_load<float, outputs_per_tile>(inputs + batch * input_len + input_offset + outputs_per_tile);
            }
            result = xmx::dpas<8, Batch, float, float, fp16, fp16>(result, weight_low, activation_low);
            result = xmx::dpas<8, Batch, float, float, fp16, fp16>(result, weight_high, activation_high);
        }
    }

    if constexpr (SplitK == 1) {
        block_store<float, outputs_per_tile>(outputs + output, result);
        return;
    }
    slm_block_store<float, Batch * outputs_per_tile>(local_id * Batch * outputs_per_tile * sizeof(float), result);
    barrier();
    if (split_id < Batch) {
        const uint32_t                batch_id    = split_id;
        simd<float, outputs_per_tile> output_data = 0.0f;
        uint32_t                      slm_offset  = (output_tile * SplitK * Batch * outputs_per_tile + batch_id * outputs_per_tile) * sizeof(float);
        for (uint32_t split = 0; split < SplitK; ++split) {
            output_data += slm_block_load<float, outputs_per_tile>(slm_offset);
            slm_offset += Batch * outputs_per_tile * sizeof(float);
        }
        block_store<float, outputs_per_tile>(outputs + batch_id * output_len + output, output_data);
    }
}

template <uint32_t Batch, uint32_t SplitK, uint32_t SplitN>
bool run_gemv_q4k_split_impl(sycl::queue * q, uint8_t * inputs, uint8_t * weights, uint8_t * scales, uint8_t * dm, uint8_t * outputs, unsigned batch, unsigned input_len, unsigned output_len) {
    constexpr uint32_t outputs_per_tile    = 16;
    constexpr uint32_t output_tiles_per_wg = SplitN / outputs_per_tile;
    constexpr uint32_t local_range         = output_tiles_per_wg * SplitK;
    const uint64_t     elements            = static_cast<uint64_t>(input_len) * output_len;
    const uint64_t     block_count         = elements / q4k_block_size;
    const uint64_t     input_bytes         = static_cast<uint64_t>(batch) * input_len * sizeof(float);
    const uint64_t     output_bytes        = static_cast<uint64_t>(batch) * output_len * sizeof(float);
    if (output_len % 32 != 0 || output_len % SplitN != 0 || !q->get_device().has(sycl::aspect::ext_intel_matrix)) {
        return false;
    }

    const size_t   max_work_group_size = q->get_device().get_info<sycl::info::device::max_work_group_size>();
    const uint64_t local_mem_size      = q->get_device().get_info<sycl::info::device::local_mem_size>();
    const uint64_t partial_bytes       = static_cast<uint64_t>(local_range) * Batch * outputs_per_tile * sizeof(float);
    if (local_range > max_work_group_size || local_mem_size < partial_bytes) {
        return false;
    }

    const fp16 *  d      = reinterpret_cast<const fp16 *>(dm);
    const fp16 *  dmin   = d + block_count;
    const float * input  = reinterpret_cast<const float *>(inputs);
    float *       output = reinterpret_cast<float *>(outputs);
    try {
        const sycl::range<1> local(local_range);
        const sycl::range<1> global((output_len + SplitN - 1) / SplitN * local_range);
        q->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<1>(global, local),
                             [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL { gemv_q4k_split<Batch, SplitK, SplitN>(input, weights, scales, d, dmin, output, input_len, output_len, item, item.get_group(0)); });
        });
        return true;
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }
}

template <uint32_t Batch> bool submit_gemv_q4k_aos(sycl::queue & q, const float * inputs, const block_q4_K * weights, float * outputs, uint32_t input_len, uint32_t output_len) {
    constexpr uint32_t local_range = 16;
    for (uint32_t output_begin = 0; output_begin < output_len; output_begin += q4k_aos_slice_rows) {
        const uint32_t       output_count = sycl::min(q4k_aos_slice_rows, output_len - output_begin);
        const sycl::range<1> global((output_count + local_range - 1) / local_range * local_range);
        const sycl::range<1> local(local_range);
        q.submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<1>(global, local), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL { gemv_q4k_aos<Batch>(inputs, weights, outputs, input_len, output_len, output_begin, output_count, item); });
        });
    }
    return true;
}

bool run_gemv_q4k_impl(sycl::queue * q,
                       uint8_t *     inputs,
                       uint8_t *     weights,
                       uint8_t *     scales,
                       uint8_t *     dm,
                       uint8_t *     outputs,
                       unsigned      batch,
                       unsigned      input_len,
                       unsigned      output_len,
                       unsigned      input_precision,
                       unsigned      output_precision,
                       uint8_t *     shuffleTt) {
    const size_t  block_count = static_cast<size_t>(input_len / q4k_block_size) * output_len;
    fp16 *        d           = reinterpret_cast<fp16 *>(dm);
    fp16 *        dmin        = d + block_count;
    const float * input       = reinterpret_cast<const float *>(inputs);
    float *       output      = reinterpret_cast<float *>(outputs);

    try {
        const bool use_xmx = q->get_device().has(sycl::aspect::ext_intel_matrix);
        switch (batch) {
            case 1:
                return run_gemv_q4k_split_impl<1, 8, 32>(q, inputs, weights, scales, dm, outputs, batch, input_len, output_len);
            case 2:
                return run_gemv_q4k_split_impl<2, 8, 32>(q, inputs, weights, scales, dm, outputs, batch, input_len, output_len);
            case 3:
                return run_gemv_q4k_split_impl<3, 8, 32>(q, inputs, weights, scales, dm, outputs, batch, input_len, output_len);
            case 4:
                return run_gemv_q4k_split_impl<4, 8, 32>(q, inputs, weights, scales, dm, outputs, batch, input_len, output_len);
            case 5:
                return run_gemv_q4k_split_impl<5, 8, 32>(q, inputs, weights, scales, dm, outputs, batch, input_len, output_len);
            case 6:
                return run_gemv_q4k_split_impl<6, 8, 32>(q, inputs, weights, scales, dm, outputs, batch, input_len, output_len);
            case 7:
                return run_gemv_q4k_split_impl<7, 8, 32>(q, inputs, weights, scales, dm, outputs, batch, input_len, output_len);
            case 8:
                return run_gemv_q4k_split_impl<8, 8, 32>(q, inputs, weights, scales, dm, outputs, batch, input_len, output_len);
            default:
                return false;
        }
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }
}

template <uint32_t Batch, uint32_t SplitK, uint32_t SplitN>
ESIMD_INLINE void gemv_q41_xmx(const float * inputs, const uint8_t * weights, const fp16 * scales, const fp16 * minima, float * outputs, uint32_t input_len, uint32_t output_len, sycl::nd_item<1> item) {
    constexpr uint32_t outputs_per_tile    = 16;
    constexpr uint32_t output_tiles_per_wg = SplitN / outputs_per_tile;
    constexpr uint32_t local_range         = output_tiles_per_wg * SplitK;
    static_assert(SplitN % outputs_per_tile == 0);
    static_assert(SplitK >= Batch);

    const uint32_t local_id       = item.get_local_id(0);
    const uint32_t output_tile    = local_id / SplitK;
    const uint32_t split_id       = local_id % SplitK;
    const uint32_t output         = item.get_group(0) * SplitN + output_tile * outputs_per_tile;
    const uint32_t metadata_half  = (output / outputs_per_tile) & 1;
    const uint32_t blocks_per_row = input_len / q41_block_size;
    slm_init(local_range * Batch * outputs_per_tile * sizeof(float));

    simd<float, Batch * outputs_per_tile> result = 0.0f;
    for (uint32_t block = split_id; block < blocks_per_row; block += SplitK) {
        const uint32_t       metadata_block = (output / 32) * blocks_per_row + block;
        const simd<fp16, 16> weight_d       = block_load<fp16, 16>(scales + metadata_block * 32 + metadata_half * outputs_per_tile);
        const simd<fp16, 16> weight_m       = block_load<fp16, 16>(minima + metadata_block * 32 + metadata_half * outputs_per_tile);
        simd<uint32_t, 16>   weight_offsets(0, 1);
        weight_offsets *= input_len / 2;
        weight_offsets += output * input_len / 2 + block * q41_value_bytes;

        simd<uint8_t, 256> packed_weights;
        packed_weights.template bit_cast_view<uint32_t>() =
            __ESIMD_ENS::lsc_gather<uint32_t, 4, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, outputs_per_tile, uint32_t>(reinterpret_cast<const uint32_t *>(weights), weight_offsets);

        simd<uint8_t, 256> shuffled_weights;
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            shuffled_weights.template bit_cast_view<uint16_t>().template select<16, 1>(32 * k)      = packed_weights.template bit_cast_view<uint16_t>().template select<16, 2>(32 * k);
            shuffled_weights.template bit_cast_view<uint16_t>().template select<16, 1>(32 * k + 16) = packed_weights.template bit_cast_view<uint16_t>().template select<16, 2>(32 * k + 1);
        }

        simd<fp16, 256> weight_low  = shuffled_weights & 0x0f;
        simd<fp16, 256> weight_high = shuffled_weights >> 4;
        simd<fp16, 32>  expanded_d;
        simd<fp16, 32>  expanded_m;
        expanded_d.template select<16, 2>(0) = weight_d;
        expanded_d.template select<16, 2>(1) = weight_d;
        expanded_m.template select<16, 2>(0) = weight_m;
        expanded_m.template select<16, 2>(1) = weight_m;
#pragma unroll
        for (uint32_t k = 0; k < 8; ++k) {
            weight_low.template select<32, 1>(k * 32)  = weight_low.template select<32, 1>(k * 32) * expanded_d + expanded_m;
            weight_high.template select<32, 1>(k * 32) = weight_high.template select<32, 1>(k * 32) * expanded_d + expanded_m;
        }

        simd<fp16, Batch * outputs_per_tile> activation_low;
        simd<fp16, Batch * outputs_per_tile> activation_high;
        const uint32_t                       input_offset = block * q41_block_size;
#pragma unroll
        for (uint32_t batch = 0; batch < Batch; ++batch) {
            activation_low.template select<outputs_per_tile, 1>(batch * outputs_per_tile)  = block_load<float, outputs_per_tile>(inputs + batch * input_len + input_offset);
            activation_high.template select<outputs_per_tile, 1>(batch * outputs_per_tile) = block_load<float, outputs_per_tile>(inputs + batch * input_len + input_offset + outputs_per_tile);
        }
        result = xmx::dpas<8, Batch, float, float, fp16, fp16>(result, weight_low, activation_low);
        result = xmx::dpas<8, Batch, float, float, fp16, fp16>(result, weight_high, activation_high);
    }

    slm_block_store<float, Batch * outputs_per_tile>(local_id * Batch * outputs_per_tile * sizeof(float), result);
    barrier();
    if (split_id < Batch) {
        const uint32_t                batch_id    = split_id;
        simd<float, outputs_per_tile> output_data = 0.0f;
        uint32_t                      slm_offset  = (output_tile * SplitK * Batch * outputs_per_tile + batch_id * outputs_per_tile) * sizeof(float);
        for (uint32_t split = 0; split < SplitK; ++split) {
            output_data += slm_block_load<float, outputs_per_tile>(slm_offset);
            slm_offset += Batch * outputs_per_tile * sizeof(float);
        }
        block_store<float, outputs_per_tile>(outputs + batch_id * output_len + output, output_data);
    }
}

template <uint32_t Batch, uint32_t SplitK, uint32_t SplitN>
bool submit_gemv_q41_xmx(sycl::queue & q, const float * inputs, const uint8_t * weights, const fp16 * scales, const fp16 * minima, float * outputs, uint32_t input_len, uint32_t output_len) {
    constexpr uint32_t   outputs_per_tile    = 16;
    constexpr uint32_t   output_tiles_per_wg = SplitN / outputs_per_tile;
    constexpr uint32_t   local_range         = output_tiles_per_wg * SplitK;
    const sycl::range<1> global(output_len / SplitN * local_range);
    const sycl::range<1> local(local_range);
    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(global, local), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL { gemv_q41_xmx<Batch, SplitK, SplitN>(inputs, weights, scales, minima, outputs, input_len, output_len, item); });
    });
    return true;
}

template <uint32_t Batch, uint32_t SplitK, uint32_t SplitN, bool ReduceTopK = false>
ESIMD_INLINE void gemv_q5k_xmx(const float *   inputs,
                               const uint8_t * weights_low,
                               const uint8_t * weights_high,
                               const uint8_t * scales,
                               const fp16 *    d,
                               const fp16 *    dmin,
                               float *         outputs,
                               uint32_t        input_len,
                                uint32_t        output_len,
                                nd_item<1>      item,
                                uint32_t        output_group,
                                const float *   route_weights = nullptr) {
    constexpr uint32_t outputs_per_tile    = 16;
    constexpr uint32_t output_tiles_per_wg = SplitN / outputs_per_tile;
    constexpr uint32_t local_range         = output_tiles_per_wg * SplitK;
    static_assert(Batch >= 1 && Batch <= 8, "DPAS repeat count must be 1..8");
    static_assert(SplitN > 0 && SplitN % outputs_per_tile == 0);
    static_assert(SplitK >= Batch);
    static_assert(q5k_block_size == 256 && q5k_scale_bytes == 12 && q5k_value_bytes == 128);
    static_assert(uint64_t(local_range) * Batch * outputs_per_tile * sizeof(float) <= std::numeric_limits<uint32_t>::max(), "SLM byte offset overflow");

    const uint32_t local_id       = item.get_local_id(0);
    const uint32_t output_tile    = ReduceTopK ? 0 : local_id / SplitK;
    const uint32_t split_id       = local_id % SplitK;
    const uint32_t output         = output_group * SplitN + output_tile * outputs_per_tile;
    const uint32_t metadata_half  = (output / outputs_per_tile) & 1;
    const uint32_t blocks_per_row = input_len / q5k_block_size;
    const bool     active         = output < output_len;

    // Inactive N-tail work-items still participate in the existing reduction.
    // SplitK==1 implies Batch==1 here, so no SLM or barrier is needed.
    if constexpr (SplitK > 1) {
        slm_init(local_range * Batch * outputs_per_tile * (ReduceTopK ? 8 : 1) * sizeof(float));
    }
    simd<float, Batch * outputs_per_tile> result = 0.0f;

    // The vector contains ONLY the stride between the 16 N rows.
    // Large tensor offsets are added to the pointer in size_t, not uint32_t.
    simd<uint32_t, 16> weight_offsets(0, 1);
    weight_offsets *= input_len / 2;

#if Q5K_GEMV_PAIR_META_GATHER
    // Four uint32 words per 16-byte plane; adjacent planes are 32 bytes apart.
    simd<uint32_t, 32> metadata_offsets0(0, 1);
    metadata_offsets0                    = ((metadata_offsets0 >> 2) << 5) + ((metadata_offsets0 & 3) << 2) + metadata_half * 16;
    simd<uint32_t, 16> metadata_offsets1 = metadata_offsets0.template select<16, 1>(0).read() + 8 * 32;
#endif

    if (active) {
        for (uint32_t block = split_id; block < blocks_per_row; block += SplitK) {
            const size_t                        metadata_block = size_t(output / 32) * blocks_per_row + block;
            simd<uint8_t, q5k_scale_bytes * 16> metadata_packed;
#if Q5K_GEMV_PAIR_META_GATHER
            // Exactly 192 useful bytes, no full-N32 metadata overfetch.
            // 12 x 16-byte block_load becomes two VS=1 gathers (128 B + 64 B).
            metadata_packed.template bit_cast_view<uint32_t>().template select<32, 1>(0) =
                __ESIMD_ENS::lsc_gather<uint32_t, 1, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 32, uint32_t>(reinterpret_cast<const uint32_t *>(scales + metadata_block * 384),
                                                                                                                                                                      metadata_offsets0);
            metadata_packed.template bit_cast_view<uint32_t>().template select<16, 1>(32) =
                __ESIMD_ENS::lsc_gather<uint32_t, 1, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(reinterpret_cast<const uint32_t *>(scales + metadata_block * 384),
                                                                                                                                                                      metadata_offsets1);
#else
#    pragma unroll
            for (uint32_t byte = 0; byte < q5k_scale_bytes; ++byte) {
                metadata_packed.template select<16, 1>(byte * 16) = block_load<uint8_t, 16>(scales + (metadata_block * q5k_scale_bytes + byte) * 32 + metadata_half * 16);
            }
#endif
            const simd<fp16, 16> metadata_d    = block_load<fp16, 16>(d + metadata_block * 32 + metadata_half * 16);
            const simd<fp16, 16> metadata_dmin = block_load<fp16, 16>(dmin + metadata_block * 32 + metadata_half * 16);

#if Q5K_GEMV_PAIR_WIDE_QS
            // Two adjacent K32 groups, still compressed: 32 bytes/N row.
            // No extra FP16 tile, no look-ahead past this K256 block.
            simd<uint8_t, 512> packed_weights;
#else
            simd<uint8_t, 256> packed_weights;
#endif
#pragma unroll
            for (uint32_t group = 0; group < 8; ++group) {
#if Q5K_GEMV_PAIR_WIDE_QS
                if ((group & 1) == 0) {
                    packed_weights.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 8, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(
                        reinterpret_cast<const uint32_t *>(weights_low + size_t(output) * (input_len / 2) + size_t(block) * q5k_value_bytes + group * 16), weight_offsets);
                }
                const uint32_t packed_word_base = (group & 1) * 128;
#else
                packed_weights.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 4, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(
                    reinterpret_cast<const uint32_t *>(weights_low + size_t(output) * (input_len / 2) + size_t(block) * q5k_value_bytes + group * 16), weight_offsets);
                const uint32_t packed_word_base = 0;
#endif
                // New qh layout: uint16_t [N32][K256][8][2][32].
                // In H: bit j = bit5 of even K; bit (8+j) = bit5 of odd K.
                const size_t       high_offset      = (metadata_block * 8 + group) * 128;
                simd<uint16_t, 16> packed_high_low  = block_load<uint16_t, 16>(reinterpret_cast<const uint16_t *>(weights_high + high_offset) + metadata_half * 16);
                simd<uint16_t, 16> packed_high_high = block_load<uint16_t, 16>(reinterpret_cast<const uint16_t *>(weights_high + high_offset) + 32 + metadata_half * 16);

                // Issue independent activation loads before consuming qh/metadata.
                simd<fp16, Batch * 16> activation_low;
                simd<fp16, Batch * 16> activation_high;
                const size_t           input_offset = size_t(block) * q5k_block_size + group * 32;
#pragma unroll
                for (uint32_t batch = 0; batch < Batch; ++batch) {
#if Q5K_GEMV_PAIR_FUSED_INPUT
                    simd<fp16, 32> activation                          = block_load<float, 32>(inputs + size_t(batch) * input_len + input_offset);
                    activation_low.template select<16, 1>(batch * 16)  = activation.template select<16, 1>(0);
                    activation_high.template select<16, 1>(batch * 16) = activation.template select<16, 1>(16);
#else
                    activation_low.template select<16, 1>(batch * 16)  = block_load<float, 16>(inputs + size_t(batch) * input_len + input_offset);
                    activation_high.template select<16, 1>(batch * 16) = block_load<float, 16>(inputs + size_t(batch) * input_len + input_offset + 16);
#endif
                }

                simd<uint8_t, 16> scale_codes;
                simd<uint8_t, 16> min_codes;
                if (group < 4) {
                    scale_codes = metadata_packed.template select<16, 1>(group * 16) & 0x3f;
                    min_codes   = metadata_packed.template select<16, 1>((group + 4) * 16) & 0x3f;
                } else {
                    scale_codes = (metadata_packed.template select<16, 1>((group + 4) * 16) & 0x0f) | ((metadata_packed.template select<16, 1>((group - 4) * 16) >> 6) << 4);
                    min_codes   = (metadata_packed.template select<16, 1>((group + 4) * 16) >> 4) | ((metadata_packed.template select<16, 1>(group * 16) >> 6) << 4);
                }
                // Keep GEMV numerical scaling: raw FP32 A -> FP16 A, no /4 or *4.
                const simd<fp16, 16> group_scales = metadata_d * simd<fp16, 16>(scale_codes);
                const simd<fp16, 16> group_biases = metadata_dmin * simd<fp16, 16>(min_codes) * fp16(-1.0f);
                simd<fp16, 32>       expanded_scales;
                simd<fp16, 32>       expanded_biases;
                expanded_scales.template select<16, 2>(0) = group_scales;
                expanded_scales.template select<16, 2>(1) = group_scales;
                expanded_biases.template select<16, 2>(0) = group_biases;
                expanded_biases.template select<16, 2>(1) = group_biases;

                simd<fp16, 256> weight_low;
                simd<fp16, 256> weight_high;
#pragma unroll
                for (uint32_t pair = 0; pair < 8; ++pair) {
                    // LSC multi-element gather returns [dword][N lane].
                    // Direct source-region read replaces shuffled_weights entirely.
                    simd<uint16_t, 16> packed_pair = packed_weights.template bit_cast_view<uint16_t>().template select<16, 2>(packed_word_base + (pair / 2) * 32 + (pair & 1));
                    simd<uint16_t, 16> bit5_low;
                    simd<uint16_t, 16> bit5_high;
                    if (pair < 4) {
                        bit5_low  = (packed_high_low << (4 - pair)) & 0x1010;
                        bit5_high = (packed_high_high << (4 - pair)) & 0x1010;
                    } else {
                        bit5_low  = (packed_high_low >> (pair - 4)) & 0x1010;
                        bit5_high = (packed_high_high >> (pair - 4)) & 0x1010;
                    }
                    simd<uint16_t, 16> quant_low                  = (packed_pair & 0x0f0f) | bit5_low;
                    simd<uint16_t, 16> quant_high                 = ((packed_pair >> 4) & 0x0f0f) | bit5_high;
                    simd<fp16, 32>     values_low                 = quant_low.template bit_cast_view<uint8_t>().read();
                    simd<fp16, 32>     values_high                = quant_high.template bit_cast_view<uint8_t>().read();
                    weight_low.template select<32, 1>(pair * 32)  = values_low * expanded_scales + expanded_biases;
                    weight_high.template select<32, 1>(pair * 32) = values_high * expanded_scales + expanded_biases;
                }

                // Original DPAS count, order, accumulator and K split are retained.
                result = xmx::dpas<8, Batch, float, float, fp16, fp16>(result, weight_low, activation_low);
                result = xmx::dpas<8, Batch, float, float, fp16, fp16>(result, weight_high, activation_high);
            }
        }
    }

    if constexpr (ReduceTopK) {
        static_assert(Batch == 1 && SplitK == 2 && SplitN == 16);
        slm_block_store<float, 16>(local_id * 16 * sizeof(float), result);
        barrier();
        if (local_id == 0 && active) {
            simd<float, 16> sum = 0.0f;
#pragma unroll
            for (uint32_t route = 0; route < 8; ++route) {
                simd<float, 16> value = slm_block_load<float, 16>((route * 2) * 16 * sizeof(float));
                value += slm_block_load<float, 16>((route * 2 + 1) * 16 * sizeof(float));
                sum += value * route_weights[route];
            }
            block_store<float, 16>(outputs + output, sum);
        }
    } else if constexpr (SplitK == 1) {
        if (active) {
            block_store<float, outputs_per_tile>(outputs + output, result);
        }
    } else {
        // The normal 1/2/4/8 batch case keeps the original contiguous store.
        if constexpr ((Batch & (Batch - 1)) == 0) {
            slm_block_store<float, Batch * outputs_per_tile>(local_id * Batch * outputs_per_tile * sizeof(float), result);
        } else {
            // Also support repeat counts 3/5/6/7 without a non-power-of-two block store.
#pragma unroll
            for (uint32_t batch = 0; batch < Batch; ++batch) {
                slm_block_store<float, 16>((local_id * Batch * outputs_per_tile + batch * 16) * sizeof(float), result.template select<16, 1>(batch * 16).read());
            }
        }
        barrier();
        if (split_id < Batch && active) {
            const uint32_t                batch_id    = split_id;
            simd<float, outputs_per_tile> output_data = 0.0f;
            uint32_t                      slm_offset  = (output_tile * SplitK * Batch * outputs_per_tile + batch_id * outputs_per_tile) * sizeof(float);
#if Q5K_GEMV_PAIR_REDUCE4
            if constexpr (Batch == 1 && SplitK >= 4) {
                // Four consecutive split partials per SLM load. Addition order stays 0..SplitK-1.
                for (uint32_t i = 0; i < SplitK / 4; ++i) {
                    simd<float, 64> partials = slm_block_load<float, 64>(slm_offset);
#    pragma unroll
                    for (uint32_t j = 0; j < 4; ++j) {
                        output_data += partials.template select<16, 1>(j * 16);
                    }
                    slm_offset += 64 * sizeof(float);
                }
                for (uint32_t i = 0; i < SplitK % 4; ++i) {
                    output_data += slm_block_load<float, 16>(slm_offset);
                    slm_offset += 16 * sizeof(float);
                }
            } else
#endif
            {
                for (uint32_t i = 0; i < SplitK; ++i) {
                    output_data += slm_block_load<float, 16>(slm_offset);
                    slm_offset += Batch * outputs_per_tile * sizeof(float);
                }
            }
            block_store<float, outputs_per_tile>(outputs + size_t(batch_id) * output_len + output, output_data);
        }
    }
}

template <uint32_t Batch, uint32_t SplitK, uint32_t SplitN>
bool submit_gemv_q5k_xmx(sycl::queue &   q,
                         const float *   inputs,
                         const uint8_t * weights_low,
                         const uint8_t * weights_high,
                         const uint8_t * scales,
                         const fp16 *    d,
                         const fp16 *    dmin,
                         float *         outputs,
                         uint32_t        input_len,
                         uint32_t        output_len) {
    constexpr uint32_t outputs_per_tile    = 16;
    constexpr uint32_t output_tiles_per_wg = SplitN / outputs_per_tile;
    constexpr uint32_t local_range         = output_tiles_per_wg * SplitK;
    static_assert(Batch >= 1 && Batch <= 8 && SplitK >= Batch);
    static_assert(SplitN > 0 && SplitN % outputs_per_tile == 0);
    if (output_len == 0) {
        return true;
    }
    if (!inputs || !weights_low || !weights_high || !scales || !d || !dmin || !outputs || input_len == 0 || input_len % 256 != 0 || output_len % 32 != 0 || uint64_t(input_len / 2) * 15 > std::numeric_limits<uint32_t>::max()) {
        return false;  // Caller can select its generic fallback.
    }
    const size_t         group_count = (size_t(output_len) + SplitN - 1) / SplitN;
    const sycl::range<1> global(group_count * local_range);
    const sycl::range<1> local(local_range);
    // Existing asynchronous contract: input/weight producer dependencies belong to the caller.
    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(global, local),
                         [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL { gemv_q5k_xmx<Batch, SplitK, SplitN>(inputs, weights_low, weights_high, scales, d, dmin, outputs, input_len, output_len, item, item.get_group(0)); });
    });
    return true;
}

constexpr uint32_t q6k_value_bytes = 128;

template <uint32_t Batch, uint32_t SplitK, uint32_t SplitN>
ESIMD_INLINE void
gemv_q6k_xmx(const float * inputs, const uint8_t * weights_low, const uint8_t * weights_high, const int8_t * scales, const fp16 * d, float * outputs, uint32_t input_len, uint32_t output_len, nd_item<1> item, uint32_t output_group) {
    constexpr uint32_t outputs_per_tile    = 16;
    constexpr uint32_t output_tiles_per_wg = SplitN / outputs_per_tile;
    constexpr uint32_t local_range         = output_tiles_per_wg * SplitK;

    static_assert(Batch >= 1 && Batch <= 8, "DPAS repeat count must be 1..8");
    static_assert(SplitN > 0 && SplitN % outputs_per_tile == 0);
    static_assert(SplitK >= Batch);
    static_assert(q6k_block_size == 256);
    static_assert(q6k_value_bytes == 128);
    static_assert(uint64_t(local_range) * Batch * outputs_per_tile * sizeof(float) <= std::numeric_limits<uint32_t>::max(), "SLM byte offset overflow");

    const uint32_t local_id       = item.get_local_id(0);
    const uint32_t output_tile    = local_id / SplitK;
    const uint32_t split_id       = local_id % SplitK;
    const uint32_t output         = output_group * SplitN + output_tile * outputs_per_tile;
    const uint32_t metadata_half  = (output / outputs_per_tile) & 1;
    const uint32_t blocks_per_row = input_len / q6k_block_size;
    const bool     active         = output < output_len;

    if constexpr (SplitK > 1) {
        slm_init(local_range * Batch * outputs_per_tile * sizeof(float));
    }

    simd<float, Batch * outputs_per_tile> result = 0.0f;

    // 16 output rows, stride between rows in the shuffled ql surface.
    simd<uint32_t, 16> weight_offsets(0, 1);
    weight_offsets *= input_len / 2;

#if Q6K_GEMV_PAIR_META_GATHER
    // scales layout: int8 [metadata_block][16][32].
    // For one N16 half, each plane contributes 16 bytes = 4 dwords.
    // One SIMD32 gather fetches 8 planes; two gathers fetch all 16 planes.
    simd<uint32_t, 32> metadata_offsets0(0, 1);
    metadata_offsets0                    = ((metadata_offsets0 >> 2) << 5) + ((metadata_offsets0 & 3) << 2) + metadata_half * 16;
    simd<uint32_t, 32> metadata_offsets1 = metadata_offsets0 + 8 * 32;
#endif

    if (active) {
        for (uint32_t block = split_id; block < blocks_per_row; block += SplitK) {
            const size_t metadata_block = size_t(output / 32) * blocks_per_row + block;

            // -------------------------------------------------------------
            // Q6_K metadata: 16 signed scales for this K256 and N16.
            // -------------------------------------------------------------
            simd<int8_t, 256> metadata_scales;
#if Q6K_GEMV_PAIR_META_GATHER
            metadata_scales.template bit_cast_view<uint32_t>().template select<32, 1>(0) =
                __ESIMD_ENS::lsc_gather<uint32_t, 1, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 32, uint32_t>(reinterpret_cast<const uint32_t *>(scales + metadata_block * 16 * 32),
                                                                                                                                                                      metadata_offsets0);
            metadata_scales.template bit_cast_view<uint32_t>().template select<32, 1>(32) =
                __ESIMD_ENS::lsc_gather<uint32_t, 1, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 32, uint32_t>(reinterpret_cast<const uint32_t *>(scales + metadata_block * 16 * 32),
                                                                                                                                                                      metadata_offsets1);
#else
#    pragma unroll
            for (uint32_t scale_group = 0; scale_group < 16; ++scale_group) {
                metadata_scales.template select<16, 1>(scale_group * 16) = block_load<int8_t, 16>(scales + (metadata_block * 16 + scale_group) * 32 + metadata_half * 16);
            }
#endif

            // qh shuffle produces signed bytes equal to 4*(q-32).
            // GEMV A is NOT divided by four, so compensate once per K256 here.
            const simd<fp16, 16> metadata_d = block_load<fp16, 16>(d + metadata_block * 32 + metadata_half * 16) * fp16(0.25f);

#if Q6K_GEMV_PAIR_WIDE_QS
            // Two adjacent K32 groups, still compressed: 32 B per output row.
            // This halves ql gather instruction count without keeping a second
            // dequantized FP16 tile live.
            simd<uint8_t, 512> packed_weights;
#else
            simd<uint8_t, 256> packed_weights;
#endif

#pragma unroll
            for (uint32_t group = 0; group < 8; ++group) {
                // ---------------------------------------------------------
                // ql: exactly the same [N][K32][16B] layout as the Q6 GEMM.
                // ---------------------------------------------------------
#if Q6K_GEMV_PAIR_WIDE_QS
                if ((group & 1) == 0) {
                    packed_weights.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 8, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(
                        reinterpret_cast<const uint32_t *>(weights_low + size_t(output) * (input_len / 2) + size_t(block) * q6k_value_bytes + group * 16), weight_offsets);
                }
                const uint32_t packed_word_base = (group & 1) * 128;
#else
                packed_weights.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 4, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(
                    reinterpret_cast<const uint32_t *>(weights_low + size_t(output) * (input_len / 2) + size_t(block) * q6k_value_bytes + group * 16), weight_offsets);
                const uint32_t packed_word_base = 0;
#endif

                // ---------------------------------------------------------
                // qh: new K2-pair layout.
                //
                // Q5_K's fast GEMV path benefits from contiguous block loads.
                // Q6_K has four 64-byte qh planes; an N16 tile needs one
                // contiguous 32-byte slice from each plane.  Use block loads
                // instead of a 32-lane scatter/gather and do not keep an
                // address-vector live for the whole kernel.
                //
                // Low K16 consumes planes 0/1.  High K16 consumes planes 2/3.
                // ---------------------------------------------------------
                const size_t     high_group_offset = (metadata_block * 8 + group) * 256;
                const uint16_t * high_group        = reinterpret_cast<const uint16_t *>(weights_high + high_group_offset);

                simd<uint16_t, 32> qh_low;
                qh_low.template select<16, 1>(0)  = block_load<uint16_t, 16>(high_group + metadata_half * 16);
                qh_low.template select<16, 1>(16) = block_load<uint16_t, 16>(high_group + 32 + metadata_half * 16);

                // Independent A load is issued before qh decode and scale math.
                simd<fp16, Batch * 16> activation_low;
                simd<fp16, Batch * 16> activation_high;
                const size_t           input_offset = size_t(block) * q6k_block_size + group * 32;
#pragma unroll
                for (uint32_t batch = 0; batch < Batch; ++batch) {
#if Q6K_GEMV_PAIR_FUSED_INPUT
                    simd<fp16, 32> activation                          = block_load<float, 32>(inputs + size_t(batch) * input_len + input_offset);
                    activation_low.template select<16, 1>(batch * 16)  = activation.template select<16, 1>(0);
                    activation_high.template select<16, 1>(batch * 16) = activation.template select<16, 1>(16);
#else
                    activation_low.template select<16, 1>(batch * 16)  = block_load<float, 16>(inputs + size_t(batch) * input_len + input_offset);
                    activation_high.template select<16, 1>(batch * 16) = block_load<float, 16>(inputs + size_t(batch) * input_len + input_offset + 16);
#endif
                }

#if Q6K_GEMV_PAIR_SERIAL_B
                // ---------------------------------------------------------
                // Low K16 -> DPAS -> reuse B buffer -> High K16 -> DPAS.
                //
                // Compared with materializing weight_low + weight_high at the
                // same time, this removes one 256-fp16 B tile and one expanded
                // scale vector from the live set.  The high-qh block loads are
                // deliberately issued before the low DPAS, so their memory
                // latency can overlap the matrix instruction.
                // ---------------------------------------------------------
                simd<fp16, 256> weight_data;
                simd<fp16, 32>  expanded_scales;

                const simd<int8_t, 16> scale_codes_low    = metadata_scales.template select<16, 1>((group * 2) * 16);
                const simd<fp16, 16>   group_scales_low   = metadata_d * simd<fp16, 16>(scale_codes_low);
                expanded_scales.template select<16, 2>(0) = group_scales_low;
                expanded_scales.template select<16, 2>(1) = group_scales_low;

#    pragma unroll
                for (uint32_t pair = 0; pair < 8; ++pair) {
                    simd<uint16_t, 16> packed_pair = packed_weights.template bit_cast_view<uint16_t>().template select<16, 2>(packed_word_base + (pair / 2) * 32 + (pair & 1));

                    const uint32_t     quarter         = pair >> 2;
                    const uint32_t     pair_in_quarter = pair & 3;
                    const uint32_t     shift           = 6 - 2 * pair_in_quarter;
                    simd<uint16_t, 16> high2           = (qh_low.template select<16, 1>(quarter * 16) << shift) & 0xc0c0;
                    simd<uint16_t, 16> quant           = ((packed_pair << 2) & 0x3c3c) | high2;
                    simd<fp16, 32>     values          = quant.template bit_cast_view<int8_t>().read();

                    weight_data.template select<32, 1>(pair * 32) = values * expanded_scales;
                }

                // Prefetch the two high-K16 qh planes before low DPAS.
                simd<uint16_t, 32> qh_high;
                qh_high.template select<16, 1>(0)  = block_load<uint16_t, 16>(high_group + 64 + metadata_half * 16);
                qh_high.template select<16, 1>(16) = block_load<uint16_t, 16>(high_group + 96 + metadata_half * 16);

                result = xmx::dpas<8, Batch, float, float, fp16, fp16>(result, weight_data, activation_low);

                const simd<int8_t, 16> scale_codes_high   = metadata_scales.template select<16, 1>((group * 2 + 1) * 16);
                const simd<fp16, 16>   group_scales_high  = metadata_d * simd<fp16, 16>(scale_codes_high);
                expanded_scales.template select<16, 2>(0) = group_scales_high;
                expanded_scales.template select<16, 2>(1) = group_scales_high;

#    pragma unroll
                for (uint32_t pair = 0; pair < 8; ++pair) {
                    simd<uint16_t, 16> packed_pair = packed_weights.template bit_cast_view<uint16_t>().template select<16, 2>(packed_word_base + (pair / 2) * 32 + (pair & 1));

                    const uint32_t     quarter         = pair >> 2;
                    const uint32_t     pair_in_quarter = pair & 3;
                    const uint32_t     shift           = 6 - 2 * pair_in_quarter;
                    simd<uint16_t, 16> high2           = (qh_high.template select<16, 1>(quarter * 16) << shift) & 0xc0c0;
                    simd<uint16_t, 16> quant           = (((packed_pair >> 4) << 2) & 0x3c3c) | high2;
                    simd<fp16, 32>     values          = quant.template bit_cast_view<int8_t>().read();

                    weight_data.template select<32, 1>(pair * 32) = values * expanded_scales;
                }

                result = xmx::dpas<8, Batch, float, float, fp16, fp16>(result, weight_data, activation_high);
#else
                // Reference pair path: materialize low/high together.
                simd<uint16_t, 32> qh_high;
                qh_high.template select<16, 1>(0)  = block_load<uint16_t, 16>(high_group + 64 + metadata_half * 16);
                qh_high.template select<16, 1>(16) = block_load<uint16_t, 16>(high_group + 96 + metadata_half * 16);

                const simd<int8_t, 16> scale_codes_low   = metadata_scales.template select<16, 1>((group * 2) * 16);
                const simd<int8_t, 16> scale_codes_high  = metadata_scales.template select<16, 1>((group * 2 + 1) * 16);
                const simd<fp16, 16>   group_scales_low  = metadata_d * simd<fp16, 16>(scale_codes_low);
                const simd<fp16, 16>   group_scales_high = metadata_d * simd<fp16, 16>(scale_codes_high);

                simd<fp16, 32> expanded_scales_low;
                simd<fp16, 32> expanded_scales_high;
                expanded_scales_low.template select<16, 2>(0)  = group_scales_low;
                expanded_scales_low.template select<16, 2>(1)  = group_scales_low;
                expanded_scales_high.template select<16, 2>(0) = group_scales_high;
                expanded_scales_high.template select<16, 2>(1) = group_scales_high;

                simd<fp16, 256> weight_low;
                simd<fp16, 256> weight_high;
#    pragma unroll
                for (uint32_t pair = 0; pair < 8; ++pair) {
                    simd<uint16_t, 16> packed_pair                = packed_weights.template bit_cast_view<uint16_t>().template select<16, 2>(packed_word_base + (pair / 2) * 32 + (pair & 1));
                    const uint32_t     quarter                    = pair >> 2;
                    const uint32_t     pair_in_quarter            = pair & 3;
                    const uint32_t     shift                      = 6 - 2 * pair_in_quarter;
                    simd<uint16_t, 16> high2_low                  = (qh_low.template select<16, 1>(quarter * 16) << shift) & 0xc0c0;
                    simd<uint16_t, 16> high2_high                 = (qh_high.template select<16, 1>(quarter * 16) << shift) & 0xc0c0;
                    simd<uint16_t, 16> quant_low                  = ((packed_pair << 2) & 0x3c3c) | high2_low;
                    simd<uint16_t, 16> quant_high                 = (((packed_pair >> 4) << 2) & 0x3c3c) | high2_high;
                    simd<fp16, 32>     values_low                 = quant_low.template bit_cast_view<int8_t>().read();
                    simd<fp16, 32>     values_high                = quant_high.template bit_cast_view<int8_t>().read();
                    weight_low.template select<32, 1>(pair * 32)  = values_low * expanded_scales_low;
                    weight_high.template select<32, 1>(pair * 32) = values_high * expanded_scales_high;
                }
                result = xmx::dpas<8, Batch, float, float, fp16, fp16>(result, weight_low, activation_low);
                result = xmx::dpas<8, Batch, float, float, fp16, fp16>(result, weight_high, activation_high);
#endif
            }
        }
    }

    // ---------------------------------------------------------------------
    // SplitK reduction. Preserve the original layout; optimize only loads.
    // ---------------------------------------------------------------------
    if constexpr (SplitK == 1) {
        if (active) {
            block_store<float, outputs_per_tile>(outputs + output, result);
        }
    } else {
        if constexpr ((Batch & (Batch - 1)) == 0) {
            slm_block_store<float, Batch * outputs_per_tile>(local_id * Batch * outputs_per_tile * sizeof(float), result);
        } else {
#pragma unroll
            for (uint32_t batch = 0; batch < Batch; ++batch) {
                slm_block_store<float, 16>((local_id * Batch * outputs_per_tile + batch * 16) * sizeof(float), result.template select<16, 1>(batch * 16).read());
            }
        }

        barrier();

        if (split_id < Batch && active) {
            const uint32_t                batch_id    = split_id;
            simd<float, outputs_per_tile> output_data = 0.0f;
            uint32_t                      slm_offset  = (output_tile * SplitK * Batch * outputs_per_tile + batch_id * outputs_per_tile) * sizeof(float);

#if Q6K_GEMV_PAIR_REDUCE4
            if constexpr (Batch == 1 && SplitK >= 4) {
                for (uint32_t i = 0; i < SplitK / 4; ++i) {
                    simd<float, 64> partials = slm_block_load<float, 64>(slm_offset);
#    pragma unroll
                    for (uint32_t j = 0; j < 4; ++j) {
                        output_data += partials.template select<16, 1>(j * 16);
                    }
                    slm_offset += 64 * sizeof(float);
                }
                for (uint32_t i = 0; i < SplitK % 4; ++i) {
                    output_data += slm_block_load<float, 16>(slm_offset);
                    slm_offset += 16 * sizeof(float);
                }
            } else
#endif
            {
                for (uint32_t i = 0; i < SplitK; ++i) {
                    output_data += slm_block_load<float, 16>(slm_offset);
                    slm_offset += Batch * outputs_per_tile * sizeof(float);
                }
            }

            block_store<float, outputs_per_tile>(outputs + size_t(batch_id) * output_len + output, output_data);
        }
    }
}

template <uint32_t Batch, uint32_t SplitK, uint32_t SplitN>
bool submit_gemv_q6k_xmx(sycl::queue & q, const float * inputs, const uint8_t * weights_low, const uint8_t * weights_high, const int8_t * scales, const fp16 * d, float * outputs, uint32_t input_len, uint32_t output_len) {
    constexpr uint32_t outputs_per_tile    = 16;
    constexpr uint32_t output_tiles_per_wg = SplitN / outputs_per_tile;
    constexpr uint32_t local_range         = output_tiles_per_wg * SplitK;

    static_assert(Batch >= 1 && Batch <= 8 && SplitK >= Batch);
    static_assert(SplitN > 0 && SplitN % outputs_per_tile == 0);

    if (output_len == 0) {
        return true;
    }

    if (!inputs || !weights_low || !weights_high || !scales || !d || !outputs || input_len == 0 || input_len % 256 != 0 || output_len % 32 != 0 || uint64_t(input_len / 2) * 15 > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    const size_t         group_count = (size_t(output_len) + SplitN - 1) / SplitN;
    const sycl::range<1> global(group_count * local_range);
    const sycl::range<1> local(local_range);

    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(global, local),
                         [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL { gemv_q6k_xmx<Batch, SplitK, SplitN>(inputs, weights_low, weights_high, scales, d, outputs, input_len, output_len, item, item.get_group(0)); });
    });

    return true;
}

template <bool Packed = false> ESIMD_INLINE void load_q51_fragment(const uint8_t * weights, uint32_t block, uint32_t row, simd<fp16, 256> & low, simd<fp16, 256> & high, uint32_t columns = 704, uint32_t rows = 2816) {
    static_assert(sizeof(block_q5_1) == 24 && offsetof(block_q5_1, qh) == 4 && offsetof(block_q5_1, qs) == 8);
    simd<uint32_t, 16> dm, qh;
    simd<uint8_t, 256> packed;
    if constexpr (Packed) {
        const size_t elements                     = size_t(columns) * rows;
        const size_t tile                         = size_t(row / 16) * (columns / 32) + block;
        const auto * high_bits                    = reinterpret_cast<const uint32_t *>(weights + elements / 2);
        const auto * delta                        = reinterpret_cast<const fp16 *>(weights + elements * 5 / 8);
        const fp16 * minimum                      = delta + elements / 32;
        packed                                    = block_load<uint8_t, 256>(weights + tile * 256);
        qh                                        = block_load<uint32_t, 16>(high_bits + tile * 16);
        dm.bit_cast_view<fp16>().select<16, 2>(0) = block_load<fp16, 16>(delta + tile * 16);
        dm.bit_cast_view<fp16>().select<16, 2>(1) = block_load<fp16, 16>(minimum + tile * 16);
    } else {
        const uint32_t     row_bytes     = columns / 32 * sizeof(block_q5_1);
        simd<uint32_t, 32> metadata      = load_2d<uint32_t, 2, 16, 1, true, false>(const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(weights)), row_bytes - 1, rows - 1, row_bytes - 1, block * 6, row);
        dm                               = metadata.select<16, 1>(0);
        qh                               = metadata.select<16, 1>(16);
        packed.bit_cast_view<uint32_t>() = load_2d<uint32_t, 4, 16, 1, true, false>(const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(weights)), row_bytes - 1, rows - 1, row_bytes - 1, block * 6 + 2, row);
    }
    simd<uint8_t, 256> shuffled;
#pragma unroll
    for (uint32_t p = 0; p < 4; ++p) {
        if constexpr (!Packed) {
            shuffled.bit_cast_view<uint16_t>().select<16, 1>(p * 32)      = packed.bit_cast_view<uint16_t>().select<16, 2>(p * 32);
            shuffled.bit_cast_view<uint16_t>().select<16, 1>(p * 32 + 16) = packed.bit_cast_view<uint16_t>().select<16, 2>(p * 32 + 1);
        }
    }
    simd<float, 32> scales, minimum;
    scales.select<16, 2>(0)  = simd<float, 16>(dm.bit_cast_view<fp16>().select<16, 2>(0)) * 4.0f;
    scales.select<16, 2>(1)  = scales.select<16, 2>(0);
    minimum.select<16, 2>(0) = simd<float, 16>(dm.bit_cast_view<fp16>().select<16, 2>(1)) * 4.0f;
    minimum.select<16, 2>(1) = minimum.select<16, 2>(0);
#pragma unroll
    for (uint32_t p = 0; p < 8; ++p) {
        simd<uint16_t, 16> pair;
        if constexpr (Packed) {
            pair = packed.bit_cast_view<uint16_t>().select<16, 1>(p * 16);
        } else {
            pair = shuffled.bit_cast_view<uint16_t>().select<16, 1>(p * 16);
        }
        simd<uint16_t, 16> q_low, q_high;
        if constexpr (Packed) {
            const simd<uint16_t, 16> bits_low  = qh.bit_cast_view<uint16_t>().select<16, 1>(0);
            const simd<uint16_t, 16> bits_high = qh.bit_cast_view<uint16_t>().select<16, 1>(16);
            q_low                              = (pair & 0x0f0f) | (((bits_low >> p) & 0x0101) << 4);
            q_high                             = ((pair >> 4) & 0x0f0f) | (((bits_high >> p) & 0x0101) << 4);
        } else {
            const simd<uint32_t, 16> bits_low  = qh >> (p * 2);
            const simd<uint32_t, 16> bits_high = qh >> (16 + p * 2);
            q_low                              = (pair & 0x0f0f) | ((bits_low & 1) << 4) | ((bits_low & 2) << 11);
            q_high                             = ((pair >> 4) & 0x0f0f) | ((bits_high & 1) << 4) | ((bits_high & 2) << 11);
        }
        low.select<32, 1>(p * 32)  = simd<float, 32>(q_low.bit_cast_view<uint8_t>()) * scales + minimum;
        high.select<32, 1>(p * 32) = simd<float, 32>(q_high.bit_cast_view<uint8_t>()) * scales + minimum;
    }
}

template <uint32_t SplitK, bool Packed = false> struct gemv_q51_id_kernel {
    const uint8_t * weights;
    const float *   input;
    const int32_t * ids;
    float *         output;
    uint32_t        id_stride;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> }; }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        constexpr uint32_t columns    = 704;
        constexpr uint32_t rows       = 2816;
        constexpr uint32_t blocks     = columns / 32;
        constexpr uint32_t row_bytes  = blocks * sizeof(block_q5_1);
        constexpr uint32_t local_size = 2 * SplitK;
        const uint32_t     lane       = item.get_local_id(0);
        const uint32_t     split      = lane % SplitK;
        const uint32_t     route      = item.get_group(0) / (rows / 32);
        const uint32_t     row        = item.get_group(0) % (rows / 32) * 32 + lane / SplitK * 16;
        const int32_t      expert     = ids[(route / 8) * id_stride + route % 8];
        if (expert < 0 || expert >= 128) {
            if (split == 0) {
                block_store<float, 16>(output + route * rows + row, simd<float, 16>(0.0f));
            }
            return;
        }
        slm_init(local_size * 16 * sizeof(float));
        const uint8_t * w     = weights + size_t(expert) * rows * row_bytes;
        const float *   x     = input + route * columns;
        simd<float, 16> accum = 0.0f;
        for (uint32_t block = split; block < blocks; block += SplitK) {
            simd<fp16, 256> low, high;
            load_q51_fragment<Packed>(w, block, row, low, high);
            const simd<fp16, 16> a0 = block_load<float, 16>(x + block * 32) * 0.25f;
            const simd<fp16, 16> a1 = block_load<float, 16>(x + block * 32 + 16) * 0.25f;
            accum                   = xmx::dpas<8, 1, float, float, fp16, fp16>(accum, low, a0);
            accum                   = xmx::dpas<8, 1, float, float, fp16, fp16>(accum, high, a1);
        }
        slm_block_store<float, 16>(lane * 16 * sizeof(float), accum);
        barrier();
        if (split == 0) {
            simd<float, 16> sum = 0.0f;
#pragma unroll
            for (uint32_t s = 0; s < SplitK; ++s) {
                sum += slm_block_load<float, 16>((lane + s) * 16 * sizeof(float));
            }
            block_store<float, 16>(output + route * rows + row, sum);
        }
    }
};

struct gemv_q51_packed_kernel {
    const uint8_t * weights;
    const float *   input;
    float *         output;
    uint32_t        columns;
    uint32_t        rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> }; }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        const uint32_t  lane  = item.get_local_id(0);
        const uint32_t  split = lane % 4;
        const uint32_t  token = item.get_group(0) / (rows / 32);
        const uint32_t  row   = item.get_group(0) % (rows / 32) * 32 + lane / 4 * 16;
        simd<float, 16> accum = 0.0f;
        slm_init(8 * 16 * sizeof(float));
        for (uint32_t k = split; k < columns / 32; k += 4) {
            simd<fp16, 256> low, high;
            load_q51_fragment<true>(weights, k, row, low, high, columns, rows);
            simd<fp16, 32> a = block_load<float, 32>(input + size_t(token) * columns + k * 32) * 0.25f;
            accum            = xmx::dpas<8, 1, float, float, fp16, fp16>(accum, low, a.select<16, 1>(0).read());
            accum            = xmx::dpas<8, 1, float, float, fp16, fp16>(accum, high, a.select<16, 1>(16).read());
        }
        slm_block_store<float, 16>(lane * 16 * sizeof(float), accum);
        barrier();
        if (split == 0) {
            simd<float, 16> sum = 0.0f;
#pragma unroll
            for (uint32_t s = 0; s < 4; ++s) {
                sum += slm_block_load<float, 16>((lane + s) * 16 * sizeof(float));
            }
            block_store<float, 16>(output + size_t(token) * rows + row, sum);
        }
    }
};

struct gemm_q51_packed_kernel {
    const uint8_t * weights;
    const float *   input;
    float *         output;
    uint32_t        columns;
    uint32_t        rows;
    uint32_t        tokens;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }; }

    void operator()(sycl::id<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t   row   = item[0] * 16;
        const uint32_t   token = item[1] * 32;
        simd<float, 128> accum[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            accum[m] = 0.0f;
        }
        for (uint32_t k = 0; k < columns / 32; ++k) {
            simd<fp16, 256> low, high;
            load_q51_fragment<true>(weights, k, row, low, high, columns, rows);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const simd<fp16, 128> a0 = load_2d<float, 16, 8>(const_cast<float *>(input), columns * sizeof(float) - 1, tokens - 1, columns * sizeof(float) - 1, k * 32, token + m * 8) * 0.25f;
                const simd<fp16, 128> a1 = load_2d<float, 16, 8>(const_cast<float *>(input), columns * sizeof(float) - 1, tokens - 1, columns * sizeof(float) - 1, k * 32 + 16, token + m * 8) * 0.25f;
                accum[m]                 = xmx::dpas<8, 8, float, float, fp16, fp16>(accum[m], low, a0);
                accum[m]                 = xmx::dpas<8, 8, float, float, fp16, fp16>(accum[m], high, a1);
            }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (token + m * 8 + r < tokens) {
                    block_store<float, 16>(output + size_t(token + m * 8 + r) * rows + row, accum[m].select<16, 1>(r * 16));
                }
            }
        }
    }
};

struct gemv_q51_packed_f32_kernel {
    const uint8_t * weights;
    const float *   input;
    float *         output;
    uint32_t        columns;
    uint32_t        rows;

    void operator()(sycl::id<1> item) const SYCL_ESIMD_KERNEL {
        const uint32_t     row      = item[0] % rows;
        const uint32_t     token    = item[0] / rows;
        const size_t       elements = size_t(columns) * rows;
        const auto *       qh       = reinterpret_cast<const uint16_t *>(weights + elements / 2);
        const auto *       d        = reinterpret_cast<const fp16 *>(weights + elements * 5 / 8);
        const fp16 *       m        = d + elements / 32;
        simd<uint32_t, 8>  offsets(0, 32);
        simd<uint32_t, 16> shifts(0, 1);
        shifts              = (shifts >> 1) + (shifts & 1) * 8;
        simd<float, 32> sum = 0.0f;
        for (uint32_t k = 0; k < columns / 32; ++k) {
            const size_t             tile      = size_t(row / 16) * (columns / 32) + k;
            const size_t             index     = tile * 16 + row % 16;
            const float              scale     = d[index];
            const float              minimum   = m[index];
            const simd<uint32_t, 16> low_bits  = qh[tile * 32 + row % 16];
            const simd<uint32_t, 16> high_bits = qh[tile * 32 + 16 + row % 16];
            simd<uint16_t, 8>        codes     = __ESIMD_ENS::lsc_gather<uint16_t, 1, __ESIMD_ENS::lsc_data_size::u16u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 8, uint32_t>(
                reinterpret_cast<const uint16_t *>(weights + tile * 256 + row % 16 * 2), offsets);
            simd<uint8_t, 16>        packed = codes.bit_cast_view<uint8_t>();
            const simd<uint32_t, 16> low    = simd<uint32_t, 16>(packed & 15) | (((low_bits >> shifts) & 1) << 4);
            const simd<uint32_t, 16> high   = simd<uint32_t, 16>(packed >> 4) | (((high_bits >> shifts) & 1) << 4);
            simd<float, 32>          a      = block_load<float, 32>(input + size_t(token) * columns + k * 32);
            sum.select<16, 1>(0) += (simd<float, 16>(low) * scale + minimum) * a.select<16, 1>(0);
            sum.select<16, 1>(16) += (simd<float, 16>(high) * scale + minimum) * a.select<16, 1>(16);
        }
        output[size_t(token) * rows + row] = sycl::ext::intel::esimd::detail::sum<float, float, 32>(sum);
    }
};

template <bool Packed = false> struct gemm_q51_id_kernel {
    const uint8_t * weights;
    const fp16 *    input;
    const int32_t * routes;
    const int32_t * experts;
    float *         output;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }; }

    void operator()(sycl::id<2> item) const SYCL_ESIMD_KERNEL {
        constexpr uint32_t columns = 704;
        constexpr uint32_t rows    = 2816;
        const uint32_t     tile    = item[0];
        const uint32_t     row     = item[1] * 16;
        const int32_t      expert  = experts[tile];
        if (expert < 0) {
            return;
        }
        const uint8_t *         w   = weights + size_t(expert) * rows * (columns / 32) * sizeof(block_q5_1);
        const simd<int32_t, 32> ids = block_load<int32_t, 32>(routes + tile * 32);
        simd<float, 128>        accum[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            accum[m] = 0.0f;
        }
        for (uint32_t block = 0; block < columns / 32; ++block) {
            simd<fp16, 256> low, high;
            load_q51_fragment<Packed>(w, block, row, low, high);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const fp16 *          x  = input + size_t(tile) * 32 * columns + block * 32 * 32 + m * 128;
                const simd<fp16, 128> a0 = block_load<fp16, 128>(x);
                const simd<fp16, 128> a1 = block_load<fp16, 128>(x + 16 * 32);
                accum[m]                 = xmx::dpas<8, 8, float, float, fp16, fp16>(accum[m], low, a0);
                accum[m]                 = xmx::dpas<8, 8, float, float, fp16, fp16>(accum[m], high, a1);
            }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (ids[m * 8 + r] >= 0) {
                    block_store<float, 16>(output + size_t(ids[m * 8 + r]) * rows + row, accum[m].select<16, 1>(r * 16));
                }
            }
        }
    }
};

template <uint32_t split_k, uint32_t split_n, bool CoalescedMetadata = false, bool Block2DWeights = false>
bool submit_gemv_q4k_id_impl(sycl::queue &   q,
                        const uint8_t * weights,
                        const float *   input,
                        const int32_t * ids,
                        float *         output,
                        uint32_t        input_len,
                        uint32_t        output_len,
                        uint32_t        route_count,
                        size_t          expert_stride,
                        size_t          input_stride,
                        size_t          output_stride) {
    constexpr uint32_t local    = split_n / 16 * split_k;
    const size_t       elements = static_cast<size_t>(input_len) * output_len;
    const size_t       blocks   = elements / q4k_block_size;
    const uint32_t     groups   = output_len / split_n;

    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(route_count * groups * local, local), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const uint32_t  group        = item.get_group(0);
            const uint32_t  route        = group / groups;
            const uint32_t  output_group = group % groups;
            const uint8_t * expert       = weights + static_cast<size_t>(ids[route]) * expert_stride;
            const uint8_t * scales       = expert + elements / 2;
            const fp16 *    d            = reinterpret_cast<const fp16 *>(scales + blocks * q4k_scale_bytes);
            const fp16 *    dmin         = d + blocks;
            const float *   route_input  = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(input) + static_cast<size_t>(route) * input_stride);
            float *         route_output = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(output) + static_cast<size_t>(route) * output_stride);
            gemv_q4k_split<1, split_k, split_n, CoalescedMetadata, Block2DWeights>(route_input, expert, scales, d, dmin, route_output, input_len, output_len, item, output_group);
        });
    });
    return true;
}

bool submit_gemv_q4k_id(sycl::queue & q, const uint8_t * weights, const float * input, const int32_t * ids,
                        float * output, uint32_t input_len, uint32_t output_len, uint32_t route_count,
                        size_t expert_stride, size_t input_stride, size_t output_stride) {
    if (input_len == 2816 && output_len == 1408 && route_count == 8) {
        GGML_SYCL_DEBUG("%s: K=%u N=%u routes=%u split_k=11 split_n=16\n", __func__, input_len, output_len, route_count);
        if (reinterpret_cast<uintptr_t>(weights) % 64 == 0 && expert_stride % 64 == 0) {
            return submit_gemv_q4k_id_impl<11, 16, true, true>(q, weights, input, ids, output, input_len, output_len, route_count, expert_stride, input_stride, output_stride);
        }
        return submit_gemv_q4k_id_impl<11, 16, true>(q, weights, input, ids, output, input_len, output_len, route_count, expert_stride, input_stride, output_stride);
    }
    return submit_gemv_q4k_id_impl<2, 16>(q, weights, input, ids, output, input_len, output_len, route_count, expert_stride, input_stride, output_stride);
}

template <bool Precise = false>
bool submit_gemv_q4k_id_swiglu(sycl::queue & q, const uint8_t * up_weights, const uint8_t * gate_weights,
                               const float * input, const int32_t * ids, float * output, uint32_t input_len,
                               uint32_t output_len, uint32_t route_count, size_t up_stride, size_t gate_stride,
                               size_t input_stride, size_t output_stride, uint32_t tokens, size_t input_token_stride,
                               size_t ids_token_stride, size_t output_token_stride) {
    constexpr uint32_t split_k = 2;
    constexpr uint32_t rows_per_tile = 16;
    const uint32_t groups = output_len / rows_per_tile;
    const size_t elements = size_t(input_len) * output_len;
    const size_t blocks = elements / q4k_block_size;

    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(tokens * route_count * groups * split_k, split_k), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const uint32_t token = item.get_group(0) / (route_count * groups);
            const uint32_t route = item.get_group(0) / groups % route_count;
            const uint32_t output_tile = item.get_group(0) % groups;
            const uint32_t split_id = item.get_local_id(0);
            const uint32_t output_row = output_tile * rows_per_tile;
            const uint32_t metadata_half = output_tile & 1;
            const uint32_t blocks_per_row = input_len / q4k_block_size;
            const int32_t * token_ids = reinterpret_cast<const int32_t *>(reinterpret_cast<const uint8_t *>(ids) + token * ids_token_stride);
            const uint8_t * expert_up = up_weights + size_t(token_ids[route]) * up_stride;
            const uint8_t * expert_gate = gate_weights + size_t(token_ids[route]) * gate_stride;
            const uint8_t * matrices[2] = { expert_up, expert_gate };
            const float * route_input = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(input) + token * input_token_stride + size_t(route) * input_stride);
            float * route_output = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(output) + token * output_token_stride + size_t(route) * output_stride);
            simd<float, rows_per_tile> partial[2] = { 0.0f, 0.0f };
            slm_init(2 * split_k * rows_per_tile * sizeof(float));

#pragma unroll
            for (uint32_t matrix = 0; matrix < 2; ++matrix) {
                const uint8_t * weight = matrices[matrix];
                const uint8_t * scales = weight + elements / 2;
                const fp16 * d = reinterpret_cast<const fp16 *>(scales + blocks * q4k_scale_bytes);
                const fp16 * dmin = d + blocks;
                for (uint32_t block = split_id; block < blocks_per_row; block += split_k) {
                    const uint32_t metadata_block = output_tile / 2 * blocks_per_row + block;
                    simd<uint8_t, q4k_scale_bytes * rows_per_tile> metadata_packed;
#pragma unroll
                    for (uint32_t byte = 0; byte < q4k_scale_bytes; ++byte) {
                        metadata_packed.template select<rows_per_tile, 1>(byte * rows_per_tile) = block_load<uint8_t, rows_per_tile>(scales + (metadata_block * q4k_scale_bytes + byte) * 32 + metadata_half * rows_per_tile);
                    }
                    const simd<fp16, rows_per_tile> metadata_d = block_load<fp16, rows_per_tile>(d + metadata_block * 32 + metadata_half * rows_per_tile);
                    const simd<fp16, rows_per_tile> metadata_dmin = block_load<fp16, rows_per_tile>(dmin + metadata_block * 32 + metadata_half * rows_per_tile);
#pragma unroll
                    for (uint32_t group = 0; group < 8; ++group) {
                        simd<uint32_t, rows_per_tile> weight_offsets(0, 1);
                        weight_offsets *= input_len / 2;
                        weight_offsets += output_row * blocks_per_row * q4k_value_bytes + block * q4k_value_bytes + group * 16;
                        simd<uint8_t, 256> packed_weights;
                        packed_weights.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 4, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, rows_per_tile, uint32_t>(
                            reinterpret_cast<const uint32_t *>(weight), weight_offsets);
                        simd<uint8_t, 256> shuffled_weights;
#pragma unroll
                        for (uint32_t k = 0; k < 4; ++k) {
                            shuffled_weights.template bit_cast_view<uint16_t>().template select<16, 1>(32 * k) = packed_weights.template bit_cast_view<uint16_t>().template select<16, 2>(32 * k);
                            shuffled_weights.template bit_cast_view<uint16_t>().template select<16, 1>(32 * k + 16) = packed_weights.template bit_cast_view<uint16_t>().template select<16, 2>(32 * k + 1);
                        }
                        simd<uint8_t, rows_per_tile> scale_codes;
                        simd<uint8_t, rows_per_tile> min_codes;
                        if (group < 4) {
                            scale_codes = metadata_packed.template select<rows_per_tile, 1>(group * rows_per_tile) & 0x3f;
                            min_codes = metadata_packed.template select<rows_per_tile, 1>((group + 4) * rows_per_tile) & 0x3f;
                        } else {
                            scale_codes = (metadata_packed.template select<rows_per_tile, 1>((group + 4) * rows_per_tile) & 0x0f) | ((metadata_packed.template select<rows_per_tile, 1>((group - 4) * rows_per_tile) >> 6) << 4);
                            min_codes = (metadata_packed.template select<rows_per_tile, 1>((group + 4) * rows_per_tile) >> 4) | ((metadata_packed.template select<rows_per_tile, 1>(group * rows_per_tile) >> 6) << 4);
                        }
                        // Avoid rounding scale/min separately before the MTP SwiGLU.
                        using scale_type = std::conditional_t<Precise, float, fp16>;
                        const simd<scale_type, rows_per_tile> group_scales = simd<scale_type, rows_per_tile>(metadata_d) * simd<scale_type, rows_per_tile>(scale_codes);
                        const simd<scale_type, rows_per_tile> group_biases = simd<scale_type, rows_per_tile>(metadata_dmin) * simd<scale_type, rows_per_tile>(min_codes) * scale_type(-1.0f);
                        simd<fp16, 256> weight_low = shuffled_weights & 0x0f;
                        simd<fp16, 256> weight_high = shuffled_weights >> 4;
                        simd<scale_type, 32> expanded_scales;
                        simd<scale_type, 32> expanded_biases;
                        expanded_scales.template select<16, 2>(0) = group_scales;
                        expanded_scales.template select<16, 2>(1) = group_scales;
                        expanded_biases.template select<16, 2>(0) = group_biases;
                        expanded_biases.template select<16, 2>(1) = group_biases;
#pragma unroll
                        for (uint32_t k = 0; k < 8; ++k) {
                            weight_low.template select<32, 1>(k * 32) = simd<scale_type, 32>(weight_low.template select<32, 1>(k * 32)) * expanded_scales + expanded_biases;
                            weight_high.template select<32, 1>(k * 32) = simd<scale_type, 32>(weight_high.template select<32, 1>(k * 32)) * expanded_scales + expanded_biases;
                        }
                        const uint32_t input_offset = block * q4k_block_size + group * 32;
                        simd<fp16, rows_per_tile> activation_low = block_load<float, rows_per_tile>(route_input + input_offset);
                        simd<fp16, rows_per_tile> activation_high = block_load<float, rows_per_tile>(route_input + input_offset + rows_per_tile);
                        partial[matrix] = xmx::dpas<8, 1, float, float, fp16, fp16>(partial[matrix], weight_low, activation_low);
                        partial[matrix] = xmx::dpas<8, 1, float, float, fp16, fp16>(partial[matrix], weight_high, activation_high);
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
                block_store<float, rows_per_tile>(route_output + output_row, (gate / (1.0f + exp(-gate))) * up);
            }
        });
    });
    return true;
}

bool submit_gemv_q5k_id(sycl::queue &   q,
                        const uint8_t * weights,
                        const float *   input,
                        const int32_t * ids,
                        float *         output,
                        uint32_t        input_len,
                        uint32_t        output_len,
                        uint32_t        route_count,
                        size_t          expert_stride,
                        size_t          input_stride,
                        size_t          output_stride) {
    constexpr uint32_t split_k  = 2;
    constexpr uint32_t split_n  = 16;
    constexpr uint32_t local    = split_k;
    const size_t       elements = static_cast<size_t>(input_len) * output_len;
    const size_t       blocks   = elements / q5k_block_size;
    const uint32_t     groups   = output_len / split_n;

    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(route_count * groups * local, local), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const uint32_t  group        = item.get_group(0);
            const uint32_t  route        = group / groups;
            const uint32_t  output_group = group % groups;
            const uint8_t * expert       = weights + static_cast<size_t>(ids[route]) * expert_stride;
            const uint8_t * high         = expert + elements / 2;
            const uint8_t * scales       = high + elements / 8;
            const fp16 *    d            = reinterpret_cast<const fp16 *>(scales + blocks * q5k_scale_bytes);
            const fp16 *    dmin         = d + blocks;
            const float *   route_input  = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(input) + static_cast<size_t>(route) * input_stride);
            float *         route_output = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(output) + static_cast<size_t>(route) * output_stride);
            gemv_q5k_xmx<1, split_k, split_n>(route_input, expert, high, scales, d, dmin, route_output, input_len, output_len, item, output_group);
        });
    });
    return true;
}

bool submit_gemv_q5k_id_reduce(sycl::queue &   q,
                               const uint8_t * weights,
                               const float *   input,
                               const int32_t * ids,
                               const float *   route_weights,
                               float *         output,
                               size_t          expert_stride,
                               size_t          input_stride,
                               uint32_t        tokens,
                               size_t          ids_token_stride) {
    constexpr uint32_t input_len  = 512;
    constexpr uint32_t output_len = 2048;
    constexpr uint32_t topk       = 8;
    constexpr uint32_t split_k    = 2;
    constexpr size_t   elements   = size_t(input_len) * output_len;
    constexpr size_t   blocks     = elements / q5k_block_size;

    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(tokens * output_len / 16 * topk * split_k, topk * split_k), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const uint32_t  token        = item.get_group(0) / (output_len / 16);
            const uint32_t  output_tile  = item.get_group(0) % (output_len / 16);
            const uint32_t  route        = item.get_local_id(0) / split_k;
            const int32_t * token_ids    = reinterpret_cast<const int32_t *>(reinterpret_cast<const uint8_t *>(ids) + token * ids_token_stride);
            const uint8_t * expert       = weights + size_t(token_ids[route]) * expert_stride;
            const uint8_t * high         = expert + elements / 2;
            const uint8_t * scales       = high + elements / 8;
            const fp16 *    d            = reinterpret_cast<const fp16 *>(scales + blocks * q5k_scale_bytes);
            const fp16 *    dmin         = d + blocks;
            const float *   route_input  = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(input) + size_t(token * topk + route) * input_stride);
            gemv_q5k_xmx<1, split_k, 16, true>(route_input, expert, high, scales, d, dmin, output + token * output_len, input_len, output_len, item, output_tile, route_weights + token * topk);
        });
    });
    return true;
}

bool submit_gemv_q6k_id(sycl::queue &   q,
                        const uint8_t * weights,
                        const float *   input,
                        const int32_t * ids,
                        float *         output,
                        uint32_t        input_len,
                        uint32_t        output_len,
                        uint32_t        route_count,
                        size_t          expert_stride,
                        size_t          input_stride,
                        size_t          output_stride) {
    constexpr uint32_t split_k  = 2;
    constexpr uint32_t split_n  = 32;
    constexpr uint32_t local    = 2 * split_k;
    const size_t       elements = static_cast<size_t>(input_len) * output_len;
    const uint32_t     groups   = output_len / split_n;

    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(route_count * groups * local, local), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const uint32_t  group        = item.get_group(0);
            const uint32_t  route        = group / groups;
            const uint32_t  output_group = group % groups;
            const uint8_t * expert       = weights + static_cast<size_t>(ids[route]) * expert_stride;
            const uint8_t * high         = expert + elements / 2;
            const int8_t *  scales       = reinterpret_cast<const int8_t *>(high + elements / 4);
            const fp16 *    d            = reinterpret_cast<const fp16 *>(scales + elements / 16);
            const float *   route_input  = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(input) + static_cast<size_t>(route) * input_stride);
            float *         route_output = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(output) + static_cast<size_t>(route) * output_stride);
            gemv_q6k_xmx<1, split_k, split_n>(route_input, expert, high, scales, d, route_output, input_len, output_len, item, output_group);
        });
    });
    return true;
}

}  // namespace

bool run_gemm_q41(sycl::queue * q, uint8_t * inputs, uint8_t * weights, uint8_t * scales, uint8_t * zps, uint8_t * outputs, unsigned token_len, unsigned input_len, unsigned output_len, uint8_t * shuffleTt) {
    const uint32_t blockWidth         = 4096;
    uint32_t       threadShuffleH     = (input_len + blockWidth - 1) / blockWidth;
    uint32_t       alignedTokenLen    = (token_len + 255) / 256 * 256;
    uint32_t       threadShuffleV     = alignedTokenLen / 16;
    uint32_t       localThreadShuffle = 32;

    uint8_t * outputScratch = shuffleTt + alignedTokenLen * input_len * sizeof(fp16);

    sycl::range<2>    GlobalRangeShuffle(localThreadShuffle * threadShuffleH, threadShuffleV);
    sycl::range<2>    LocalRangeShuffle(localThreadShuffle, 1);
    sycl::nd_range<2> RangeShuffle(GlobalRangeShuffle, LocalRangeShuffle);

    try {
        sycl::event e = q->submit([&](handler & cgh) { cgh.parallel_for(RangeShuffle, [=](nd_item<2> ndi) SYCL_ESIMD_KERNEL { shuffle_input((float *) inputs, (fp16 *) shuffleTt, token_len, input_len, ndi); }); });
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }

    uint32_t threadA        = (token_len + 255) / 256;
    uint32_t threadB        = (output_len + 255) / 256;
    uint32_t localThreadNum = 32;

    sycl::range<2>    GlobalRange(localThreadNum * threadB, threadA);
    sycl::range<2>    LocalRange(localThreadNum, 1);
    sycl::nd_range<2> Range(GlobalRange, LocalRange);

    try {
        sycl::event e = q->submit(
            [&](handler & cgh) { cgh.parallel_for(Range, gemm_q41_xmx16_kernel{ (fp16 *) shuffleTt, (uint8_t *) weights, (fp16 *) scales, (fp16 *) zps, (float *) outputs, token_len, input_len, output_len, (float *) outputScratch }); });
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }

    uint32_t tailStart = token_len / 64 * 64;
    uint32_t tailLen   = token_len - tailStart;
    if (tailLen > 0) {
        q->memcpy((float *) outputs + tailStart * output_len, outputScratch, tailLen * output_len * sizeof(float));
    }
    return true;
}

bool run_gemm_q4k(sycl::queue * q, uint8_t * inputs, uint8_t * weights, uint8_t * scales, uint8_t * dm, uint8_t * outputs, unsigned token_len, unsigned input_len, unsigned output_len, uint8_t * shuffleTt) {
    const uint64_t elements             = static_cast<uint64_t>(input_len) * output_len;
    const uint64_t input_bytes          = static_cast<uint64_t>(token_len) * input_len * sizeof(float);
    const uint64_t output_bytes         = static_cast<uint64_t>(token_len) * output_len * sizeof(float);
    const uint64_t aligned_tokens       = (static_cast<uint64_t>(token_len) + 255) / 256 * 256;
    const uint64_t shuffle_bytes        = aligned_tokens * input_len * sizeof(fp16);
    const uint64_t output_scratch_bytes = static_cast<uint64_t>(64) * output_len * sizeof(float);
    if (q == nullptr || inputs == nullptr || weights == nullptr || scales == nullptr || dm == nullptr || outputs == nullptr || shuffleTt == nullptr || token_len == 0 || input_len == 0 || output_len == 0 ||
        !q->has_property<sycl::property::queue::in_order>() || input_len % q4k_block_size != 0 || output_len % 32 != 0 || elements / 2 > std::numeric_limits<uint32_t>::max() ||
        elements / q4k_block_size * q4k_scale_bytes > std::numeric_limits<uint32_t>::max() || input_bytes > std::numeric_limits<uint32_t>::max() || output_bytes > std::numeric_limits<uint32_t>::max() ||
        shuffle_bytes > std::numeric_limits<uint32_t>::max() || output_scratch_bytes > std::numeric_limits<size_t>::max() - shuffle_bytes) {
        return false;
    }

    const size_t       block_count    = static_cast<size_t>(input_len / q4k_block_size) * output_len;
    fp16 *             d              = reinterpret_cast<fp16 *>(dm);
    fp16 *             dmin           = d + block_count;
    uint8_t *          output_scratch = shuffleTt + shuffle_bytes;
    constexpr uint32_t block_width    = 4096;
    const uint32_t     shuffle_h      = (input_len + block_width - 1) / block_width;
    // Inactive 64-token GEMM tiles return before reading the input.
    const uint32_t     shuffle_v      = (token_len + 63) / 64 * 4;

    try {
        q->submit([&](sycl::handler & cgh) {
            const sycl::range<2> global(32 * shuffle_h, shuffle_v);
            const sycl::range<2> local(32, 1);
            cgh.parallel_for(sycl::nd_range<2>(global, local), [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL { shuffle_input(reinterpret_cast<const float *>(inputs), reinterpret_cast<fp16 *>(shuffleTt), token_len, input_len, item); });
        });

        uint32_t threadA        = (token_len + 255) / 256;
        uint32_t threadB        = (output_len + 255) / 256;
        uint32_t localThreadNum = 32;

        q->submit([&](sycl::handler & cgh) {
            sycl::range<2> global(localThreadNum * threadB, threadA);
            sycl::range<2> local(localThreadNum, 1);
            // sycl::nd_range<2> Range(GlobalRange, LocalRange);
            cgh.parallel_for(sycl::nd_range<2>(global, local),
                             gemm_q4k_kernel{ reinterpret_cast<const fp16 *>(shuffleTt), weights, scales, d, dmin, reinterpret_cast<float *>(outputs), token_len, input_len, output_len, reinterpret_cast<float *>(output_scratch) });
        });
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }

    return true;
}

bool run_gemm_q5k(sycl::queue * q, uint8_t * inputs, uint8_t * weights_low, uint8_t * weights_high, uint8_t * scales, uint8_t * dm, uint8_t * outputs, unsigned token_len, unsigned input_len, unsigned output_len, uint8_t * scratch) {
    const uint64_t elements             = static_cast<uint64_t>(input_len) * output_len;
    const uint64_t input_bytes          = static_cast<uint64_t>(token_len) * input_len * sizeof(float);
    const uint64_t output_bytes         = static_cast<uint64_t>(token_len) * output_len * sizeof(float);
    const uint64_t aligned_tokens       = (static_cast<uint64_t>(token_len) + 255) / 256 * 256;
    const uint64_t shuffle_bytes        = aligned_tokens * input_len * sizeof(fp16);
    const uint64_t output_scratch_bytes = static_cast<uint64_t>(64) * output_len * sizeof(float);
    if (q == nullptr || inputs == nullptr || weights_low == nullptr || weights_high == nullptr || scales == nullptr || dm == nullptr || outputs == nullptr || scratch == nullptr || token_len == 0 || input_len == 0 || output_len == 0 ||
        !q->has_property<sycl::property::queue::in_order>() || input_len % q5k_block_size != 0 || output_len % 32 != 0 || elements / 2 > std::numeric_limits<uint32_t>::max() || elements / 8 > std::numeric_limits<uint32_t>::max() ||
        elements / q5k_block_size * q5k_scale_bytes > std::numeric_limits<uint32_t>::max() || input_bytes > std::numeric_limits<uint32_t>::max() || output_bytes > std::numeric_limits<uint32_t>::max() ||
        shuffle_bytes > std::numeric_limits<uint32_t>::max() || output_scratch_bytes > std::numeric_limits<size_t>::max() - shuffle_bytes) {
        return false;
    }

    const size_t       block_count    = static_cast<size_t>(input_len / q5k_block_size) * output_len;
    fp16 *             d              = reinterpret_cast<fp16 *>(dm);
    fp16 *             dmin           = d + block_count;
    uint8_t *          output_scratch = scratch + shuffle_bytes;
    constexpr uint32_t block_width    = 4096;
    const uint32_t     shuffle_h      = (input_len + block_width - 1) / block_width;
    const uint32_t     shuffle_v      = (token_len + 63) / 64 * 4;

    try {
        q->submit([&](sycl::handler & cgh) {
            const sycl::range<2> global(32 * shuffle_h, shuffle_v);
            const sycl::range<2> local(32, 1);
            cgh.parallel_for(sycl::nd_range<2>(global, local), [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL { shuffle_input(reinterpret_cast<const float *>(inputs), reinterpret_cast<fp16 *>(scratch), token_len, input_len, item); });
        });
        q->submit([&](sycl::handler & cgh) {
            const sycl::range<2> global(32 * ((output_len + 255) / 256), aligned_tokens / 256);
            const sycl::range<2> local(32, 1);
            cgh.parallel_for(sycl::nd_range<2>(global, local), gemm_q5k_kernel{ reinterpret_cast<const fp16 *>(scratch), weights_low, weights_high, scales, d, dmin, reinterpret_cast<float *>(outputs), token_len, input_len, output_len,
                                                                                reinterpret_cast<float *>(output_scratch) });
        });

    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }

    return true;
}

bool run_gemm_q6k(sycl::queue * q, uint8_t * inputs, uint8_t * weights_low, uint8_t * weights_high, uint8_t * scales, uint8_t * d, uint8_t * outputs, unsigned token_len, unsigned input_len, unsigned output_len, uint8_t * scratch) {
    const uint64_t elements             = static_cast<uint64_t>(input_len) * output_len;
    const uint64_t input_bytes          = static_cast<uint64_t>(token_len) * input_len * sizeof(float);
    const uint64_t output_bytes         = static_cast<uint64_t>(token_len) * output_len * sizeof(float);
    const uint64_t aligned_tokens       = (static_cast<uint64_t>(token_len) + 255) / 256 * 256;
    const uint64_t shuffle_bytes        = aligned_tokens * input_len * sizeof(fp16);
    const uint64_t output_scratch_bytes = static_cast<uint64_t>(64) * output_len * sizeof(float);
    if (q == nullptr || inputs == nullptr || weights_low == nullptr || weights_high == nullptr || scales == nullptr || d == nullptr || outputs == nullptr || scratch == nullptr || token_len == 0 || input_len == 0 || output_len == 0 ||
        !q->has_property<sycl::property::queue::in_order>() || input_len % q6k_block_size != 0 || output_len % 32 != 0 || elements / 2 > std::numeric_limits<uint32_t>::max() || elements / 4 > std::numeric_limits<uint32_t>::max() ||
        elements / 16 > std::numeric_limits<uint32_t>::max() || elements / q6k_block_size * sizeof(fp16) > std::numeric_limits<uint32_t>::max() || input_bytes > std::numeric_limits<uint32_t>::max() ||
        output_bytes > std::numeric_limits<uint32_t>::max() || shuffle_bytes > std::numeric_limits<uint32_t>::max() || output_scratch_bytes > std::numeric_limits<size_t>::max() - shuffle_bytes) {
        return false;
    }

    uint8_t *          output_scratch = scratch + shuffle_bytes;
    constexpr uint32_t block_width    = 4096;
    const uint32_t     shuffle_h      = (input_len + block_width - 1) / block_width;
    const uint32_t     shuffle_v      = aligned_tokens / 16;

    try {
        q->submit([&](sycl::handler & cgh) {
            const sycl::range<2> global(32 * shuffle_h, shuffle_v);
            const sycl::range<2> local(32, 1);
            cgh.parallel_for(sycl::nd_range<2>(global, local), [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL { shuffle_input(reinterpret_cast<const float *>(inputs), reinterpret_cast<fp16 *>(scratch), token_len, input_len, item); });
        });

        q->submit([&](sycl::handler & cgh) {
            const sycl::range<2> global(32 * ((output_len + 255) / 256), aligned_tokens / 256);
            const sycl::range<2> local(32, 1);
            cgh.parallel_for(sycl::nd_range<2>(global, local), gemm_q6k_kernel{ reinterpret_cast<const fp16 *>(scratch), weights_low, weights_high, reinterpret_cast<const int8_t *>(scales), reinterpret_cast<const fp16 *>(d),
                                                                                reinterpret_cast<float *>(outputs), token_len, input_len, output_len, reinterpret_cast<float *>(output_scratch) });
        });

    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }

    return true;
}

bool run_gemv_q41(sycl::queue * q,
                  uint8_t *     inputs,
                  uint8_t *     weights,
                  uint8_t *     scales,
                  uint8_t *     minima,
                  uint8_t *     outputs,
                  unsigned      batch,
                  unsigned      input_len,
                  unsigned      output_len,
                  unsigned      input_precision,
                  unsigned      output_precision,
                  uint8_t *     shuffleTt) {
    const uint64_t elements     = static_cast<uint64_t>(input_len) * output_len;
    const uint64_t input_bytes  = static_cast<uint64_t>(batch) * input_len * sizeof(float);
    const uint64_t output_bytes = static_cast<uint64_t>(batch) * output_len * sizeof(float);
    if (q == nullptr || inputs == nullptr || weights == nullptr || scales == nullptr || minima == nullptr || outputs == nullptr || batch == 0 || batch > 8 || input_len == 0 || output_len == 0 || input_len % q41_block_size != 0 ||
        output_len % 32 != 0 || elements / 2 > std::numeric_limits<uint32_t>::max() || elements / q41_block_size * sizeof(fp16) > std::numeric_limits<uint32_t>::max() || input_bytes > std::numeric_limits<uint32_t>::max() ||
        output_bytes > std::numeric_limits<uint32_t>::max() || !q->get_device().has(sycl::aspect::ext_intel_matrix)) {
        return false;
    }

    const float * input  = reinterpret_cast<const float *>(inputs);
    const fp16 *  d      = reinterpret_cast<const fp16 *>(scales);
    const fp16 *  m      = reinterpret_cast<const fp16 *>(minima);
    float *       output = reinterpret_cast<float *>(outputs);
    try {
        switch (batch) {
            case 1:
                return submit_gemv_q41_xmx<1, 15, 16>(*q, input, weights, d, m, output, input_len, output_len);
            case 2:
                return submit_gemv_q41_xmx<2, 8, 32>(*q, input, weights, d, m, output, input_len, output_len);
            case 3:
                return submit_gemv_q41_xmx<3, 8, 32>(*q, input, weights, d, m, output, input_len, output_len);
            case 4:
                return submit_gemv_q41_xmx<4, 8, 32>(*q, input, weights, d, m, output, input_len, output_len);
            case 5:
                return submit_gemv_q41_xmx<5, 8, 32>(*q, input, weights, d, m, output, input_len, output_len);
            case 6:
                return submit_gemv_q41_xmx<6, 8, 32>(*q, input, weights, d, m, output, input_len, output_len);
            case 7:
                return submit_gemv_q41_xmx<7, 8, 32>(*q, input, weights, d, m, output, input_len, output_len);
            case 8:
                return submit_gemv_q41_xmx<8, 8, 32>(*q, input, weights, d, m, output, input_len, output_len);
            default:
                return false;
        }
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }
}

bool run_gemv_q4k(sycl::queue * q,
                  uint8_t *     inputs,
                  uint8_t *     weights,
                  uint8_t *     scales,
                  uint8_t *     dm,
                  uint8_t *     outputs,
                  unsigned      batch,
                  unsigned      input_len,
                  unsigned      output_len,
                  unsigned      input_precision,
                  unsigned      output_precision,
                  uint8_t *     shuffleTt) {
    return run_gemv_q4k_impl(q, inputs, weights, scales, dm, outputs, batch, input_len, output_len, input_precision, output_precision, shuffleTt);
}

bool run_gemv_q4k_aos(sycl::queue * q, uint8_t * inputs, uint8_t * weights, uint8_t * outputs, unsigned batch, unsigned input_len, unsigned output_len) {
    const uint64_t block_count  = static_cast<uint64_t>(input_len / q4k_block_size) * output_len;
    const uint64_t weight_bytes = block_count * sizeof(block_q4_K);
    const uint64_t input_bytes  = static_cast<uint64_t>(batch) * input_len * sizeof(float);
    const uint64_t output_bytes = static_cast<uint64_t>(batch) * output_len * sizeof(float);
    if (q == nullptr || inputs == nullptr || weights == nullptr || outputs == nullptr || batch == 0 || batch > 8 || input_len == 0 || output_len == 0 || input_len % q4k_block_size != 0 ||
        weight_bytes > std::numeric_limits<uint32_t>::max() || input_bytes > std::numeric_limits<uint32_t>::max() || output_bytes > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    const float *      input  = reinterpret_cast<const float *>(inputs);
    const block_q4_K * weight = reinterpret_cast<const block_q4_K *>(weights);
    float *            output = reinterpret_cast<float *>(outputs);
    try {
        switch (batch) {
            case 1:
                return submit_gemv_q4k_aos<1>(*q, input, weight, output, input_len, output_len);
            case 2:
                return submit_gemv_q4k_aos<2>(*q, input, weight, output, input_len, output_len);
            case 3:
                return submit_gemv_q4k_aos<3>(*q, input, weight, output, input_len, output_len);
            case 4:
                return submit_gemv_q4k_aos<4>(*q, input, weight, output, input_len, output_len);
            case 5:
                return submit_gemv_q4k_aos<5>(*q, input, weight, output, input_len, output_len);
            case 6:
                return submit_gemv_q4k_aos<6>(*q, input, weight, output, input_len, output_len);
            case 7:
                return submit_gemv_q4k_aos<7>(*q, input, weight, output, input_len, output_len);
            case 8:
                return submit_gemv_q4k_aos<8>(*q, input, weight, output, input_len, output_len);
            default:
                return false;
        }
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }
}

bool run_gemv_q5k(sycl::queue * q, uint8_t * inputs, uint8_t * weights_low, uint8_t * weights_high, uint8_t * scales, uint8_t * dm, uint8_t * outputs, unsigned batch, unsigned input_len, unsigned output_len) {
    const uint64_t elements     = static_cast<uint64_t>(input_len) * output_len;
    const uint64_t input_bytes  = static_cast<uint64_t>(batch) * input_len * sizeof(float);
    const uint64_t output_bytes = static_cast<uint64_t>(batch) * output_len * sizeof(float);
    if (q == nullptr || inputs == nullptr || weights_low == nullptr || weights_high == nullptr || scales == nullptr || dm == nullptr || outputs == nullptr || batch == 0 || batch > 8 || input_len == 0 || output_len == 0 ||
        input_len % q5k_block_size != 0 || output_len % 32 != 0 || elements / 2 > std::numeric_limits<uint32_t>::max() || elements / 8 > std::numeric_limits<uint32_t>::max() ||
        elements / q5k_block_size * q5k_scale_bytes > std::numeric_limits<uint32_t>::max() || input_bytes > std::numeric_limits<uint32_t>::max() || output_bytes > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    const size_t  block_count = static_cast<size_t>(input_len / q5k_block_size) * output_len;
    const fp16 *  d           = reinterpret_cast<const fp16 *>(dm);
    const fp16 *  dmin        = d + block_count;
    const float * input       = reinterpret_cast<const float *>(inputs);
    float *       output      = reinterpret_cast<float *>(outputs);
    try {
        switch (batch) {
            case 1:
                return submit_gemv_q5k_xmx<1, 15, 16>(*q, input, weights_low, weights_high, scales, d, dmin, output, input_len, output_len);
            case 2:
                return submit_gemv_q5k_xmx<2, 8, 32>(*q, input, weights_low, weights_high, scales, d, dmin, output, input_len, output_len);
            case 3:
                return submit_gemv_q5k_xmx<3, 8, 32>(*q, input, weights_low, weights_high, scales, d, dmin, output, input_len, output_len);
            case 4:
                return submit_gemv_q5k_xmx<4, 8, 32>(*q, input, weights_low, weights_high, scales, d, dmin, output, input_len, output_len);
            case 5:
                return submit_gemv_q5k_xmx<5, 8, 32>(*q, input, weights_low, weights_high, scales, d, dmin, output, input_len, output_len);
            case 6:
                return submit_gemv_q5k_xmx<6, 8, 32>(*q, input, weights_low, weights_high, scales, d, dmin, output, input_len, output_len);
            case 7:
                return submit_gemv_q5k_xmx<7, 8, 32>(*q, input, weights_low, weights_high, scales, d, dmin, output, input_len, output_len);
            case 8:
                return submit_gemv_q5k_xmx<8, 8, 32>(*q, input, weights_low, weights_high, scales, d, dmin, output, input_len, output_len);
            default:
                return false;
        }

    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }
}

bool run_gemv_q6k(sycl::queue * q, uint8_t * inputs, uint8_t * weights_low, uint8_t * weights_high, uint8_t * scales, uint8_t * d, uint8_t * outputs, unsigned batch, unsigned input_len, unsigned output_len) {
    const uint64_t elements     = static_cast<uint64_t>(input_len) * output_len;
    const uint64_t input_bytes  = static_cast<uint64_t>(batch) * input_len * sizeof(float);
    const uint64_t output_bytes = static_cast<uint64_t>(batch) * output_len * sizeof(float);
    if (q == nullptr || inputs == nullptr || weights_low == nullptr || weights_high == nullptr || scales == nullptr || d == nullptr || outputs == nullptr || batch == 0 || batch > 8 || input_len == 0 || output_len == 0 ||
        input_len % q6k_block_size != 0 || output_len % 32 != 0 || elements / 2 > std::numeric_limits<uint32_t>::max() || elements / 4 > std::numeric_limits<uint32_t>::max() || elements / 16 > std::numeric_limits<uint32_t>::max() ||
        elements / q6k_block_size * sizeof(fp16) > std::numeric_limits<uint32_t>::max() || input_bytes > std::numeric_limits<uint32_t>::max() || output_bytes > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    const float *  input   = reinterpret_cast<const float *>(inputs);
    const int8_t * scale   = reinterpret_cast<const int8_t *>(scales);
    const fp16 *   block_d = reinterpret_cast<const fp16 *>(d);
    float *        output  = reinterpret_cast<float *>(outputs);
    try {
        switch (batch) {
            case 1:
                return submit_gemv_q6k_xmx<1, 8, 32>(*q, input, weights_low, weights_high, scale, block_d, output, input_len, output_len);
            case 2:
                return submit_gemv_q6k_xmx<2, 8, 32>(*q, input, weights_low, weights_high, scale, block_d, output, input_len, output_len);
            case 3:
                return submit_gemv_q6k_xmx<3, 8, 32>(*q, input, weights_low, weights_high, scale, block_d, output, input_len, output_len);
            case 4:
                return submit_gemv_q6k_xmx<4, 8, 32>(*q, input, weights_low, weights_high, scale, block_d, output, input_len, output_len);
            case 5:
                return submit_gemv_q6k_xmx<5, 8, 32>(*q, input, weights_low, weights_high, scale, block_d, output, input_len, output_len);
            case 6:
                return submit_gemv_q6k_xmx<6, 8, 32>(*q, input, weights_low, weights_high, scale, block_d, output, input_len, output_len);
            case 7:
                return submit_gemv_q6k_xmx<7, 8, 32>(*q, input, weights_low, weights_high, scale, block_d, output, input_len, output_len);
            case 8:
                return submit_gemv_q6k_xmx<8, 8, 32>(*q, input, weights_low, weights_high, scale, block_d, output, input_len, output_len);
            default:
                return false;
        }

    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }
}

namespace ptl {

bool gemv_id_q51(ggml_backend_sycl_context & ctx, const ggml_tensor * weights, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output) {
    const gpu_arch arch  = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    const auto *   extra = static_cast<const ggml_tensor_extra_gpu *>(weights->extra);
    if ((arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u) || weights->type != GGML_TYPE_Q5_1 || input->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || output->type != GGML_TYPE_F32 ||
        ggml_get_op_params_i32(output, 3) != GGML_PREC_DEFAULT || (extra && extra->optimized_feature.reorder) || weights->ne[0] != 704 || weights->ne[1] != 2816 || weights->ne[2] != 128 || weights->ne[3] != 1 || input->ne[0] != 704 ||
        input->ne[1] != 8 || input->ne[2] < 1 || input->ne[2] > 5 || input->ne[3] != 1 || ids->ne[0] != 8 || ids->ne[1] != input->ne[2] || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(int32_t) ||
        ids->nb[1] < 8 * sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) || ids->nb[1] / sizeof(int32_t) > UINT32_MAX || output->ne[0] != 2816 || output->ne[1] != 8 || output->ne[2] != input->ne[2] || output->ne[3] != 1 ||
        !ggml_is_contiguous(weights) || !ggml_is_contiguous(input) || !ggml_is_contiguous(output) || !weights->data || !input->data || !ids->data || !output->data || reinterpret_cast<uintptr_t>(weights->data) % 64 != 0 ||
        reinterpret_cast<uintptr_t>(input->data) % 16 || reinterpret_cast<uintptr_t>(output->data) % 16 || reinterpret_cast<uintptr_t>(ids->data) % alignof(int32_t) || !ctx.stream()->has_property<sycl::property::queue::in_order>() ||
        !ctx.stream()->get_device().has(sycl::aspect::ext_intel_matrix)) {
        return false;
    }
    GGML_SYCL_DEBUG("%s: K=704 N=2816 tokens=%lld routes=8 split_k=%d activation=f16\n", __func__, (long long) input->ne[2], extra && extra->optimized_feature.ops_ptl && input->ne[2] == 1 ? 2 : 4);
    const uint32_t id_stride = ids->nb[1] / sizeof(int32_t);
    if (extra && extra->optimized_feature.ops_ptl) {
        GGML_SYCL_DEBUG("%s: Q5_1 PTL packed\n", __func__);
        if (input->ne[2] == 1) {
            GGML_SYCL_DEBUG("%s: M1 PTL packed split_k=2\n", __func__);
            ctx.stream()->parallel_for(sycl::nd_range<1>(704 * 4, 4), gemv_q51_id_kernel<2, true>{ static_cast<const uint8_t *>(weights->data), static_cast<const float *>(input->data), static_cast<const int32_t *>(ids->data),
                                                                                                   static_cast<float *>(output->data), id_stride });
            return true;
        }
        ctx.stream()->parallel_for(sycl::nd_range<1>(size_t(704 * 8) * input->ne[2], 8),
                                   gemv_q51_id_kernel<4, true>{ static_cast<const uint8_t *>(weights->data), static_cast<const float *>(input->data), static_cast<const int32_t *>(ids->data), static_cast<float *>(output->data), id_stride });
        return true;
    }
    gemv_q51_id_kernel<4> kernel{ static_cast<const uint8_t *>(weights->data), static_cast<const float *>(input->data), static_cast<const int32_t *>(ids->data), static_cast<float *>(output->data), id_stride };
    ctx.stream()->parallel_for(sycl::nd_range<1>(size_t(704 * 8) * input->ne[2], 8), kernel);
    return true;
}

void gemm_id_q51(ggml_backend_sycl_context & ctx, const ggml_tensor * weights, const fp16 * input, const int32_t * routes, const int32_t * experts, ggml_tensor * output, uint32_t tiles) {
    GGML_SYCL_DEBUG("%s: K=704 N=2816 tokens=%lld tile_m=32 activation=f16\n", __func__, (long long) output->ne[2]);
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(weights->extra);
    if (extra && extra->optimized_feature.ops_ptl) {
        GGML_SYCL_DEBUG("%s: Q5_1 PTL packed\n", __func__);
        ctx.stream()->parallel_for(sycl::range<2>(tiles, 2816 / 16), gemm_q51_id_kernel<true>{ static_cast<const uint8_t *>(weights->data), input, routes, experts, static_cast<float *>(output->data) });
    } else {
        ctx.stream()->parallel_for(sycl::range<2>(tiles, 2816 / 16), gemm_q51_id_kernel<false>{ static_cast<const uint8_t *>(weights->data), input, routes, experts, static_cast<float *>(output->data) });
    }
}

bool gemv_id(ggml_type               type,
             const void *            weights,
             const float *           input,
             const int32_t *         ids,
             float *                 output,
             uint32_t                input_len,
             uint32_t                output_len,
             uint32_t                route_count,
             size_t                  expert_stride,
             size_t                  input_stride,
             size_t                  output_stride,
             const dpct::queue_ptr & stream) {
    if (!stream || !weights || !input || !ids || !output || route_count == 0 || route_count > 8 || input_len == 0 || input_len % 256 != 0 || output_len == 0 || output_len % 32 != 0 ||
        (input_stride != 0 && input_stride < static_cast<size_t>(input_len) * sizeof(float)) || output_stride < static_cast<size_t>(output_len) * sizeof(float) || !stream->get_device().has(sycl::aspect::ext_intel_matrix)) {
        return false;
    }

    const size_t elements = static_cast<size_t>(input_len) * output_len;
    switch (type) {
        case GGML_TYPE_Q4_K:
            if (expert_stride < elements / QK_K * sizeof(block_q4_K)) {
                return false;
            }
            return submit_gemv_q4k_id(*stream, static_cast<const uint8_t *>(weights), input, ids, output, input_len, output_len, route_count, expert_stride, input_stride, output_stride);
        case GGML_TYPE_Q5_K:
            if (expert_stride < elements / QK_K * sizeof(block_q5_K)) {
                return false;
            }
            return submit_gemv_q5k_id(*stream, static_cast<const uint8_t *>(weights), input, ids, output, input_len, output_len, route_count, expert_stride, input_stride, output_stride);
        case GGML_TYPE_Q6_K:
            if (expert_stride < elements / QK_K * sizeof(block_q6_K)) {
                return false;
            }
            return submit_gemv_q6k_id(*stream, static_cast<const uint8_t *>(weights), input, ids, output, input_len, output_len, route_count, expert_stride, input_stride, output_stride);
        default:
            return false;
    }
}

bool supports_gemv_id_swiglu_q4k(ggml_backend_sycl_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                                 const ggml_tensor * input, const ggml_tensor * ids, const ggml_tensor * output) {
    const gpu_arch arch = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    const auto * stream = ctx.stream();
    if (!up || !gate || !input || !ids || !output || !stream ||
        (arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u) ||
        !stream->get_device().has(sycl::aspect::ext_intel_matrix) ||
        up->type != GGML_TYPE_Q4_K || gate->type != GGML_TYPE_Q4_K ||
        input->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || output->type != GGML_TYPE_F32 ||
        !up->data || !gate->data || !input->data || !ids->data || !output->data ||
        !ggml_is_contiguous(up) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(input) || !ggml_is_contiguous(output) ||
        up->ne[0] != 2048 || up->ne[1] != 512 || up->ne[2] != 256 || up->ne[3] != 1 ||
        !ggml_are_same_shape(up, gate) || input->ne[0] != 2048 || (input->ne[1] != 1 && input->ne[1] != 8) || input->ne[2] < 1 || input->ne[2] > 8 || input->ne[3] != 1 ||
        ids->ne[0] != 8 || ids->ne[1] != input->ne[2] || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(int32_t) ||
        output->ne[0] != 512 || output->ne[1] != 8 || output->ne[2] != input->ne[2] || output->ne[3] != 1 ||
        up->nb[2] < 2048 * 512 / QK_K * sizeof(block_q4_K) || gate->nb[2] < 2048 * 512 / QK_K * sizeof(block_q4_K)) {
        return false;
    }
    const uintptr_t out_begin = reinterpret_cast<uintptr_t>(output->data);
    const uintptr_t out_end   = out_begin + ggml_nbytes(output);
    for (const ggml_tensor * src : { up, gate, input, ids }) {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(src->data);
        if (begin < out_end && out_begin < begin + ggml_nbytes(src)) {
            return false;
        }
    }
    const auto * up_extra = static_cast<const ggml_tensor_extra_gpu *>(up->extra);
    const auto * gate_extra = static_cast<const ggml_tensor_extra_gpu *>(gate->extra);
    return up_extra && gate_extra && up_extra->optimized_feature.ops_ptl && gate_extra->optimized_feature.ops_ptl;
}

bool gemv_id_swiglu_q4k(ggml_backend_sycl_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                        const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output) {
    if (!supports_gemv_id_swiglu_q4k(ctx, up, gate, input, ids, output)) {
        return false;
    }

    GGML_SYCL_DEBUG("%s: Q4_K Gate/Up + SwiGLU M=%lld\n", __func__, (long long) input->ne[2]);
    if (input->ne[2] > 1) {
        return submit_gemv_q4k_id_swiglu<true>(*ctx.stream(), static_cast<const uint8_t *>(up->data), static_cast<const uint8_t *>(gate->data),
                                     static_cast<const float *>(input->data), static_cast<const int32_t *>(ids->data),
                                     static_cast<float *>(output->data), 2048, 512, 8, up->nb[2], gate->nb[2],
                                     input->ne[1] == 1 ? 0 : input->nb[1], output->nb[1], input->ne[2], input->nb[2], ids->nb[1], output->nb[2]);
    }
    return submit_gemv_q4k_id_swiglu(*ctx.stream(), static_cast<const uint8_t *>(up->data), static_cast<const uint8_t *>(gate->data),
                                     static_cast<const float *>(input->data), static_cast<const int32_t *>(ids->data),
                                     static_cast<float *>(output->data), 2048, 512, 8, up->nb[2], gate->nb[2],
                                      input->ne[1] == 1 ? 0 : input->nb[1], output->nb[1], input->ne[2], input->nb[2], ids->nb[1], output->nb[2]);
}

bool supports_gemv_id_reduce_q5k(ggml_backend_sycl_context & ctx, const ggml_tensor * weights, const ggml_tensor * input,
                                 const ggml_tensor * ids, const ggml_tensor * route_weights, const ggml_tensor * output, bool check_data) {
    const gpu_arch arch = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    const auto * stream = ctx.stream();
    if (!weights || !input || !ids || !route_weights || !output || !stream ||
        (arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u) ||
        !stream->get_device().has(sycl::aspect::ext_intel_matrix) ||
        weights->type != GGML_TYPE_Q5_K || input->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        route_weights->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(weights) || !ggml_is_contiguous(input) || ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0 || ids->nb[1] < 8 * sizeof(int32_t) ||
        !ggml_is_contiguous(route_weights) || !ggml_is_contiguous(output) ||
        weights->ne[0] != 512 || weights->ne[1] != 2048 || weights->ne[2] != 256 || weights->ne[3] != 1 ||
        weights->nb[2] < 512 * 2048 / QK_K * sizeof(block_q5_K) ||
        input->ne[0] != 512 || input->ne[1] != 8 || input->ne[2] < 1 || input->ne[2] > 8 || input->ne[3] != 1 ||
        ids->ne[0] != 8 || ids->ne[1] != input->ne[2] || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        route_weights->ne[0] != 1 || route_weights->ne[1] != 8 || route_weights->ne[2] != input->ne[2] || route_weights->ne[3] != 1 ||
        output->ne[0] != 2048 || output->ne[1] != input->ne[2] || output->ne[2] != 1 || output->ne[3] != 1) {
        return false;
    }
    if (!check_data) {
        return true;
    }
    if (!weights->data || !input->data || !ids->data || !route_weights->data || !output->data) {
        return false;
    }
    const uintptr_t out_begin = reinterpret_cast<uintptr_t>(output->data);
    const uintptr_t out_end   = out_begin + ggml_nbytes(output);
    for (const ggml_tensor * src : { weights, input, ids, route_weights }) {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(src->data);
        if (begin < out_end && out_begin < begin + ggml_nbytes(src)) {
            GGML_SYCL_DEBUG("%s: rejected alias with %s\n", __func__, src->name);
            return false;
        }
    }
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(weights->extra);
    return extra && extra->optimized_feature.ops_ptl;
}

bool gemv_id_reduce_q5k(ggml_backend_sycl_context & ctx, const ggml_tensor * weights, const ggml_tensor * input, const ggml_tensor * ids, const ggml_tensor * route_weights, ggml_tensor * output) {
    if (!supports_gemv_id_reduce_q5k(ctx, weights, input, ids, route_weights, output)) {
        return false;
    }
    const float * route_data = static_cast<const float *>(route_weights->data);
    GGML_SYCL_DEBUG("%s: Q5_K Down + Top-8, M=%lld K=512 N=2048\n", __func__, (long long) input->ne[2]);
    return submit_gemv_q5k_id_reduce(*ctx.stream(), static_cast<const uint8_t *>(weights->data), static_cast<const float *>(input->data), static_cast<const int32_t *>(ids->data), route_data, static_cast<float *>(output->data),
                                     weights->nb[2], input->nb[1], input->ne[2], ids->nb[1]);
}

bool supports_gemv_swiglu_q80(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                              const ggml_tensor * input, const ggml_tensor * output) {
    const gpu_arch arch = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    if (!gate || !up || !input || !output || !ctx.stream() ||
        (arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u) ||
        !ctx.stream()->get_device().has(sycl::aspect::ext_intel_matrix) ||
        gate->type != GGML_TYPE_Q8_0 || up->type != GGML_TYPE_Q8_0 ||
        input->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 ||
        !gate->data || !up->data || !input->data || !output->data ||
        !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || !ggml_is_contiguous(input) || !ggml_is_contiguous(output) ||
        gate->ne[0] != 2048 || gate->ne[1] != 512 || gate->ne[2] != 1 || gate->ne[3] != 1 ||
        !ggml_are_same_shape(gate, up) || input->ne[0] != 2048 || input->ne[1] < 1 || input->ne[1] > 8 || input->ne[2] != 1 || input->ne[3] != 1 ||
        output->ne[0] != 512 || output->ne[1] != input->ne[1] || output->ne[2] != 1 || output->ne[3] != 1) {
        return false;
    }
    const uintptr_t out_begin = reinterpret_cast<uintptr_t>(output->data);
    const uintptr_t out_end   = out_begin + ggml_nbytes(output);
    for (const ggml_tensor * src : { gate, up, input }) {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(src->data);
        if (begin < out_end && out_begin < begin + ggml_nbytes(src)) {
            return false;
        }
    }
    const auto * gate_extra = static_cast<const ggml_tensor_extra_gpu *>(gate->extra);
    const auto * up_extra   = static_cast<const ggml_tensor_extra_gpu *>(up->extra);
    return gate_extra && up_extra && gate_extra->optimized_feature.ops_ptl && up_extra->optimized_feature.ops_ptl;
}

bool gemv_swiglu_q80(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                     const ggml_tensor * input, ggml_tensor * output) {
    if (!supports_gemv_swiglu_q80(ctx, gate, up, input, output)) {
        return false;
    }
    ctx.stream()->parallel_for(sycl::nd_range<1>(input->ne[1] * 512 / 32 * 16, 16),
                               gemv_q80_swiglu_kernel{ static_cast<const float *>(input->data), static_cast<const int8_t *>(gate->data),
                                                        static_cast<const int8_t *>(up->data), static_cast<float *>(output->data) });
    GGML_SYCL_DEBUG("%s: shared expert Q8_0 Gate/Up + SwiGLU M=%lld\n", __func__, (long long) input->ne[1]);
    return true;
}

void gemm(ggml_backend_sycl_context & ctx,
          const ggml_tensor *         src0,
          const ggml_tensor *         src1,
          ggml_tensor *               dst,
          const char *                src0_dd_i,
          const float *               src1_ddf_i,
          const char *                src1_ddq_i,
          float *                     dst_dd_i,
          int64_t                     row_low,
          int64_t                     row_high,
          int64_t                     src1_ncols,
          int64_t                     src1_padded_col_size,
          const dpct::queue_ptr &     stream) {
    GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(src1_padded_col_size);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    GGML_ASSERT(row_low == 0 && row_high == src0->ne[1]);

    if (src0->type == GGML_TYPE_Q5_1) {
        const uint32_t columns = src0->ne[0];
        const uint32_t rows    = src0->ne[1];
        const uint32_t tokens  = src1_ncols;
        GGML_SYCL_DEBUG("%s: Q5_1 PTL packed K=%u N=%u M=%u src1_prec=%d\n", __func__, columns, rows, tokens, ggml_get_op_params_i32(dst, 3));
        if (ggml_get_op_params_i32(dst, 3) == GGML_PREC_F32) {
            stream->parallel_for(sycl::range<1>(size_t(rows) * tokens), gemv_q51_packed_f32_kernel{ reinterpret_cast<const uint8_t *>(src0_dd_i), src1_ddf_i, dst_dd_i, columns, rows });
        } else if (tokens <= 8) {
            stream->parallel_for(sycl::nd_range<1>(size_t(tokens) * (rows / 32) * 8, 8), gemv_q51_packed_kernel{ reinterpret_cast<const uint8_t *>(src0_dd_i), src1_ddf_i, dst_dd_i, columns, rows });
        } else {
            stream->parallel_for(sycl::range<2>(rows / 16, (tokens + 31) / 32), gemm_q51_packed_kernel{ reinterpret_cast<const uint8_t *>(src0_dd_i), src1_ddf_i, dst_dd_i, columns, rows, tokens });
        }
        return;
    }

    constexpr int64_t             gemv_max_tokens = 8;
    const size_t                  input_len       = src0->ne[0];
    const size_t                  output_len      = src0->ne[1];
    const size_t                  elements        = input_len * output_len;
    const size_t                  aligned_tokens  = (static_cast<size_t>(src1_ncols) + 255) / 256 * 256;
    const size_t                  scratch_size    = aligned_tokens * input_len * sizeof(sycl::half) + 64 * output_len * sizeof(float);
    ggml_sycl_pool_alloc<uint8_t> scratch(ctx.pool(ctx.device));
    if (src0->type != GGML_TYPE_Q8_0) {
        scratch.alloc(scratch_size);
    }
    uint8_t *                     weights  = reinterpret_cast<uint8_t *>(const_cast<char *>(src0_dd_i));
    uint8_t *                     input    = reinterpret_cast<uint8_t *>(const_cast<float *>(src1_ddf_i));
    uint8_t *                     output   = reinterpret_cast<uint8_t *>(dst_dd_i);
    bool                          success  = false;
    const bool                    use_gemv = src1_ncols <= gemv_max_tokens && (src0->type == GGML_TYPE_Q4_1 || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K);
    const auto *                  extra    = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    const bool                    q4k_aos  = src0->type == GGML_TYPE_Q4_K && extra != nullptr && !extra->optimized_feature.ops_ptl;
    const bool                    q4k_q8_1 = false;
    const bool                    q41_q8_1 = src0->type == GGML_TYPE_Q4_1 && extra != nullptr && extra->optimized_feature.ops_ptl && src1_ncols == 1 && input_len >= 3840 && input_len % 256 == 0 && output_len % 32 == 0;
    const bool                    q5k_q8_1 = false;
    const bool                    q6k_q8_1 = false;

    // GGML_LOG_INFO("%s: tensor=%s type=%s input=%zu output=%zu tokens=%" PRId64 " kernel=%s\n", __func__,
    //               src0->name, ggml_type_name(src0->type), input_len, output_len, src1_ncols,
    //               use_gemv ? "GEMV" : "GEMM");

    switch (src0->type) {
        case GGML_TYPE_Q8_0:
            run_q80(ctx, src1_ddf_i, reinterpret_cast<const int8_t *>(src0_dd_i), dst_dd_i, src1_ncols, input_len, output_len, stream);
            success = true;
            break;
        case GGML_TYPE_Q4_1:
            {
                const size_t block_count = elements / 32;
                uint8_t *    scales      = weights + elements / 2;
                uint8_t *    zps         = scales + block_count * sizeof(sycl::half);
                if (!use_gemv) {
                    success = run_gemm_q41(stream, input, weights, scales, zps, output, src1_ncols, input_len, output_len, scratch.get());
                } else {
                    success = run_gemv_q41(stream, input, weights, scales, zps, output, src1_ncols, input_len, output_len, sizeof(float), sizeof(float), scratch.get());
                }
                break;
            }
        case GGML_TYPE_Q4_K:
            {
                const size_t block_count = elements / 256;
                uint8_t *    scales      = weights + elements / 2;
                uint8_t *    dm          = scales + block_count * 12;
                if (!use_gemv) {
                    success = run_gemm_q4k(stream, input, weights, scales, dm, output, src1_ncols, input_len, output_len, scratch.get());
                } else if (q4k_aos) {
                    success = run_gemv_q4k_aos(stream, input, weights, output, src1_ncols, input_len, output_len);
                } else {
                    success = run_gemv_q4k(stream, input, weights, scales, dm, output, src1_ncols, input_len, output_len, sizeof(float), sizeof(float), scratch.get());
                }
                break;
            }
        case GGML_TYPE_Q5_K:
            {
                const size_t block_count = elements / 256;
                uint8_t *    high        = weights + elements / 2;
                uint8_t *    scales      = high + elements / 8;
                uint8_t *    dm          = scales + block_count * 12;
                if (!use_gemv) {
                    success = run_gemm_q5k(stream, input, weights, high, scales, dm, output, src1_ncols, input_len, output_len, scratch.get());
                } else {
                    success = run_gemv_q5k(stream, input, weights, high, scales, dm, output, src1_ncols, input_len, output_len);
                }
                break;
            }
        case GGML_TYPE_Q6_K:
            {
                const size_t block_count = elements / 256;
                uint8_t *    high        = weights + elements / 2;
                uint8_t *    scales      = high + elements / 4;
                uint8_t *    d           = scales + block_count * 16;
                if (!use_gemv) {
                    success = run_gemm_q6k(stream, input, weights, high, scales, d, output, src1_ncols, input_len, output_len, scratch.get());
                } else {
                    success = run_gemv_q6k(stream, input, weights, high, scales, d, output, src1_ncols, input_len, output_len);
                }
                break;
            }
        default:
            GGML_ABORT("unsupported PTL quantized matrix multiplication type: %s", ggml_type_name(src0->type));
    }

    GGML_ASSERT(success);
}

}  // namespace ptl
