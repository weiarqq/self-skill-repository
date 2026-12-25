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
#include "gqa.hpp"
#include "gqa-mask.hpp"

#include <cstdint>
#include <iostream>
#include <map>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_graph.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
using namespace sycl;
using fp16 = sycl::half;
#define DEVICE_MEM_ALIGNMENT 4096;

#define FP32_MAX (1.7e+38)
#define FP32_MIN (-1.7e+38)

using namespace std;
using namespace sycl::ext::intel::esimd;

#define GROUP_SIZE 128

ESIMD_INLINE void gqa_mat_kernel_hidden128_masked_xmx_simd16_opt(uint8_t *    query,
                                                                 uint8_t *    kCache,
                                                                 uint8_t *    vCache,
                                                                 uint8_t *    mask,
                                                                 uint8_t *    outputs,
                                                                 uint32_t     token_len,
                                                                 uint32_t     kv_len,
                                                                 uint32_t     kv_head,
                                                                 uint32_t     q_head,
                                                                 float        attn_scale,
                                                                 nd_item<2> & ndi, ptl_gqa_mask mask_info) {
    constexpr uint32_t HIDDEN       = 128;
    constexpr uint32_t QUERY_TILE   = 64;
    constexpr uint32_t KV_TILE      = 64;
    constexpr uint32_t LOCAL_THREAD = 32;

    // -----------------------------------------------------------------
    // SLM lifetime overlay.
    //
    // Startup:
    //   [0, 16384)                         : shuffled Q
    //
    // KV loop (Q is already resident in GRF):
    //   [0, 16384)                         : QK transpose scratch
    //   [16384, 24576)                     : fp16 softmax scores S
    //   [24576, 24832)                     : compensation / final sums
    //   [24832, 41216)                     : staged K, then staged V
    //
    // K/V intentionally overlap the tail of startup-Q storage. A second
    // startup barrier below guarantees every WI has pulled all Q
    // fragments into GRF before the first K store can overwrite them.
    // -----------------------------------------------------------------
    constexpr uint32_t slmOffsetQInit = 0;
    constexpr uint32_t slmOffsetQK    = 0;
    constexpr uint32_t slmOffsetS     = slmOffsetQK + LOCAL_THREAD * 128 * sizeof(float);  // 16 KiB
    constexpr uint32_t slmOffsetState = slmOffsetS + QUERY_TILE * KV_TILE * sizeof(fp16);  // +8 KiB
    constexpr uint32_t slmOffsetV     = slmOffsetState + QUERY_TILE * sizeof(float);       // +256 B
    constexpr uint32_t slmBytes       = slmOffsetV + KV_TILE * HIDDEN * sizeof(fp16);      // 41,216 B
    static_assert(slmOffsetV == 24832, "unexpected hidden128 SLM state layout");
    static_assert(slmBytes == 41216, "unexpected hidden128 optimized SLM size");
    static_assert((slmOffsetV & 0xffu) == 0, "V SLM base should remain 256B aligned");
    __ESIMD_NS::slm_init(slmBytes);

    const uint32_t h              = ndi.get_group(0);
    const uint32_t v              = ndi.get_group(1);
    const uint32_t lid            = ndi.get_local_linear_id();
    const uint32_t hh             = lid & 0x07;  // query 8-row group
    const uint32_t vv             = lid >> 3;    // key/output 16/32-column group
    const uint32_t queryTileBegin = v * QUERY_TILE;
    const uint32_t kvh            = h * kv_head / q_head;
    const uint32_t kvTileCount    = (kv_len + KV_TILE - 1) / KV_TILE;
    const uint32_t maskRowBytes   = (kv_len + 7) / 8;

    constexpr uint32_t inc16Data[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    simd<uint32_t, 16> inc16(inc16Data);
    simd<uint32_t, 64> inc64;
    inc64.select<16, 1>(0)  = inc16;
    inc64.select<16, 1>(16) = inc16 + 16;
    inc64.select<16, 1>(32) = inc16 + 32;
    inc64.select<16, 1>(48) = inc16 + 48;

    // Use exp2, matching the LGRF FlashAttention-style path. Historic
    // maxima are maintained in log2-exponent units throughout.
    const float attnScaleLog2E = attn_scale * sycl::ext::intel::esimd::detail::log2e;

    // -----------------------------------------------------------------
    // Q: global -> fp16 -> SLM shuffle -> long-lived GRF fragments.
    // This preserves the proven DPAS-A layout from the existing kernel.
    // -----------------------------------------------------------------
    const uint32_t     offsetQ   = (queryTileBegin * q_head + h) * HIDDEN;
    simd<fp16, HIDDEN> qDataBuf0 = 0.0f;
    simd<fp16, HIDDEN> qDataBuf1 = 0.0f;
    if (queryTileBegin + lid < token_len) {
        qDataBuf0 = block_load<float, HIDDEN>(reinterpret_cast<float *>(query) + offsetQ + lid * q_head * HIDDEN);
    }
    if (queryTileBegin + lid + 32 < token_len) {
        qDataBuf1 = block_load<float, HIDDEN>(reinterpret_cast<float *>(query) + offsetQ + (lid + 32) * q_head * HIDDEN);
    }

    const uint32_t bidx = lid >> 3;
    const uint32_t iidx = lid & 0x07;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t shuffledOffset = (iidx * 16 + i * 8 * 16 + bidx * 8 * 16 * 8) * sizeof(fp16);
        slm_block_store<fp16, 16>(slmOffsetQInit + shuffledOffset, qDataBuf0.select<16, 1>(i * 16));
        slm_block_store<fp16, 16>(slmOffsetQInit + 32 * HIDDEN * sizeof(fp16) + shuffledOffset, qDataBuf1.select<16, 1>(i * 16));
    }
    barrier();

    simd<fp16, 128> qData0 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 0 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData1 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 1 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData2 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 2 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData3 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 3 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData4 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 4 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData5 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 5 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData6 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 6 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData7 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 7 * 8 * 16) * sizeof(fp16));

    // Q SLM is dead now. After this barrier, QK/S/KV may safely overlay Q.
    barrier();

    // DPAS-native persistent output layout: each accumulator is 8 rows
    // x 16 output columns. This avoids the old temporary acc0..3 plus
    // row-major scatter-adds per KV tile.
    simd<float, 128> outAcc0 = 0.0f;
    simd<float, 128> outAcc1 = 0.0f;

    // Row-private online-softmax state stays in GRF for the full KV loop.
    float prevMax0    = FP32_MIN;
    float prevMax1    = FP32_MIN;
    float runningSum0 = 0.0f;
    float runningSum1 = 0.0f;

    simd<uint8_t, 8> shifter;
    shifter[0] = 1;
    shifter[1] = 2;
    shifter[2] = 4;
    shifter[3] = 8;
    shifter[4] = 16;
    shifter[5] = 32;
    shifter[6] = 64;
    shifter[7] = 128;

    for (uint32_t tile = 0; tile < kvTileCount; ++tile) {
        const uint32_t kvBegin = tile * KV_TILE;

        // -------------------------------------------------------------
        // Fast fully-masked KV-tile rejection. This is crucial for
        // causal prefill: for a 64-query tile, all future 64-key tiles
        // can be skipped before any K/V traffic or DPAS work.
        //
        // Visible-tile path needs only one dedicated barrier: the K
        // staging barrier below naturally reconverges the WG before
        // state SLM can be reused. A skipped tile uses a second barrier
        // to prevent the next tile from overwriting visibility flags
        // while a slower WI is still reading them.
        // -------------------------------------------------------------
        if (mask != nullptr) {
            bool hasVisible = false;
#pragma unroll
            for (uint32_t rowPart = 0; rowPart < 2; ++rowPart) {
                const uint32_t row = queryTileBegin + lid + rowPart * LOCAL_THREAD;
                if (row < token_len) {
                    const uint32_t maskByte = kvBegin >> 3;
                    if (mask_info.type != GGML_TYPE_I8) {
                        hasVisible |= ptl_mask::visible<64>(mask, mask_info, row, kvBegin, kv_len);
                    } else if (((maskRowBytes & 7u) == 0) && (kvBegin + KV_TILE <= kv_len)) {
                        // Common causal/dense case: one 64-bit-equivalent
                        // vector load covers the whole KV64 tile. 1 bits
                        // mean masked, so != all-ones means some key is visible.
                        simd<uint8_t, 8> bytes = block_load<uint8_t, 8>(mask + row * maskRowBytes + maskByte);
                        const auto       word  = bytes.template bit_cast_view<uint64_t>();
                        hasVisible |= word[0] != ~uint64_t(0);
                    } else {
#pragma unroll
                        for (uint32_t byte = 0; byte < KV_TILE / 8; ++byte) {
                            const uint32_t key = kvBegin + byte * 8;
                            if (key < kv_len) {
                                const uint32_t validBits = (kv_len - key < 8) ? (kv_len - key) : 8;
                                const uint32_t validMask = (validBits == 8) ? 0xffu : ((1u << validBits) - 1u);
                                hasVisible |= (mask[row * maskRowBytes + key / 8] & validMask) != validMask;
                            }
                        }
                    }
                }
            }

            slm_block_store<uint32_t, 1>(slmOffsetState + lid * sizeof(uint32_t), simd<uint32_t, 1>(hasVisible ? 1u : 0u));
            barrier();
            const simd<uint32_t, LOCAL_THREAD> visible     = slm_block_load<uint32_t, LOCAL_THREAD>(slmOffsetState);
            const bool                         tileVisible = hmax<uint32_t, uint32_t, LOCAL_THREAD>(visible) != 0;
            if (!tileVisible) {
                barrier();
                continue;
            }
        }

        // -------------------------------------------------------------
        // Cooperative K staging. This preserves the strong reuse of the
        // original 32-WI mapping: each 64x128 K tile is fetched once per
        // WG (~16 KiB), then shared by the 8 hh work-items that consume
        // the same vv 16-key slice. K and V share the same 16-KiB SLM
        // region because their lifetimes do not overlap.
        // -------------------------------------------------------------
        {
            const uint32_t     kbidx            = lid >> 4;
            const uint32_t     kiidx            = lid & 0x0f;
            simd<uint32_t, 16> scatteredOffsetK = (kvBegin + kbidx * 16 + inc16) * kv_head * HIDDEN + kvh * HIDDEN + kiidx * 8;

            simd<fp16, HIDDEN> kDataTemp0 = 0.0f;
            simd<fp16, HIDDEN> kDataTemp1 = 0.0f;
            if (kvBegin + kbidx * 16 < kv_len) {
                kDataTemp0.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 4, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(
                    reinterpret_cast<uint32_t *>(kCache), scatteredOffsetK * sizeof(fp16), kvBegin + kbidx * 16 + inc16 < kv_len);
            }
            if (kvBegin + 32 + kbidx * 16 < kv_len) {
                kDataTemp1.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 4, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(
                    reinterpret_cast<uint32_t *>(kCache), (scatteredOffsetK + 32 * kv_head * HIDDEN) * sizeof(fp16), kvBegin + 32 + kbidx * 16 + inc16 < kv_len);
            }

            slm_block_store<fp16, HIDDEN>(slmOffsetV + lid * HIDDEN * sizeof(fp16), kDataTemp0);
            slm_block_store<fp16, HIDDEN>(slmOffsetV + (lid + 32) * HIDDEN * sizeof(fp16), kDataTemp1);
        }  // retire K global-load temporaries before DPAS
        barrier();

        // -------------------------------------------------------------
        // Q @ K^T. Load one DPAS-B fragment at a time so K fragment
        // live ranges remain short. Unlike the direct-K experiment,
        // these reads hit SLM and exploit 8-way reuse across hh.
        // -------------------------------------------------------------
        simd<float, 128> qkAcc = 0.0f;
        if (kvBegin + vv * 16 < kv_len) {
#define GQA128_SLM_K_DPAS(N)                                                                                               \
    {                                                                                                                      \
        simd<fp16, 256> kData = slm_block_load<fp16, 256>(slmOffsetV + (vv * 16 * HIDDEN + (N) * 16 * 16) * sizeof(fp16)); \
        qkAcc                 = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData, qData##N);                         \
    }
            GQA128_SLM_K_DPAS(0);
            GQA128_SLM_K_DPAS(1);
            GQA128_SLM_K_DPAS(2);
            GQA128_SLM_K_DPAS(3);
            GQA128_SLM_K_DPAS(4);
            GQA128_SLM_K_DPAS(5);
            GQA128_SLM_K_DPAS(6);
            GQA128_SLM_K_DPAS(7);
#undef GQA128_SLM_K_DPAS
        }

        // Publish the 8q x 16k DPAS tile for the row-wise softmax
        // transpose. Q storage has already been retired.
        slm_block_store<float, 128>(slmOffsetQK + lid * 128 * sizeof(float), qkAcc);

        // Start V after all K-DPAS reads; keep it in
        // GRF across row-softmax. The persistent DPAS-native output
        // accumulators freed enough peak GRF to make this latency-hiding
        // schedule practical (same idea as the LGRF reference kernel).
        const uint32_t     vIndex0    = kvBegin + lid * 2;
        const uint32_t     vIndex1    = vIndex0 + 1;
        simd<fp16, HIDDEN> vDataTemp0 = 0.0f;
        simd<fp16, HIDDEN> vDataTemp1 = 0.0f;
        if (vIndex0 < kv_len) {
            vDataTemp0 = block_load<fp16, HIDDEN>(reinterpret_cast<fp16 *>(vCache) + (vIndex0 * kv_head + kvh) * HIDDEN);
        }
        if (vIndex1 < kv_len) {
            vDataTemp1 = block_load<fp16, HIDDEN>(reinterpret_cast<fp16 *>(vCache) + (vIndex1 * kv_head + kvh) * HIDDEN);
        }

        // QK must be globally visible here; this also guarantees all K SLM
        // reads are complete before the shared K/V region is overwritten by V.
        barrier();

        // -------------------------------------------------------------
        // Row-wise mask + online softmax. Two query rows per WI.
        // -------------------------------------------------------------
        const uint32_t row0    = queryTileBegin + lid * 2;
        const uint32_t row1    = row0 + 1;
        const bool     active0 = row0 < token_len;
        const bool     active1 = row1 < token_len;

        simd<float, 64> qkRow0;
        simd<float, 64> qkRow1;
        qkRow0.select<16, 1>(0)  = slm_block_load<float, 16>(slmOffsetQK + (0 * 16 * KV_TILE + lid * 32) * sizeof(float));
        qkRow0.select<16, 1>(16) = slm_block_load<float, 16>(slmOffsetQK + (1 * 16 * KV_TILE + lid * 32) * sizeof(float));
        qkRow0.select<16, 1>(32) = slm_block_load<float, 16>(slmOffsetQK + (2 * 16 * KV_TILE + lid * 32) * sizeof(float));
        qkRow0.select<16, 1>(48) = slm_block_load<float, 16>(slmOffsetQK + (3 * 16 * KV_TILE + lid * 32) * sizeof(float));
        qkRow1.select<16, 1>(0)  = slm_block_load<float, 16>(slmOffsetQK + (0 * 16 * KV_TILE + lid * 32 + 16) * sizeof(float));
        qkRow1.select<16, 1>(16) = slm_block_load<float, 16>(slmOffsetQK + (1 * 16 * KV_TILE + lid * 32 + 16) * sizeof(float));
        qkRow1.select<16, 1>(32) = slm_block_load<float, 16>(slmOffsetQK + (2 * 16 * KV_TILE + lid * 32 + 16) * sizeof(float));
        qkRow1.select<16, 1>(48) = slm_block_load<float, 16>(slmOffsetQK + (3 * 16 * KV_TILE + lid * 32 + 16) * sizeof(float));
        qkRow0 *= attnScaleLog2E;
        qkRow1 *= attnScaleLog2E;

        simd<uint32_t, 64> keyIndex = inc64 + kvBegin;
        simd<uint16_t, 64> invalid0 = 0;
        simd<uint16_t, 64> invalid1 = 0;

        if (active0) {
            if (mask != nullptr && mask_info.type == GGML_TYPE_I8) {
                simd<uint8_t, 8> maskBytes = 0;
                const uint32_t   maskByte  = kvBegin / 8;
                // Aligned vector load on the overwhelmingly common
                // kv_len % 64 == 0 case; safe scalar tail otherwise.
                if ((maskRowBytes & 7u) == 0) {
                    maskBytes = block_load<uint8_t, 8>(mask + row0 * maskRowBytes + maskByte);
                } else {
#pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) {
                        if (maskByte + i < maskRowBytes) {
                            maskBytes[i] = mask[row0 * maskRowBytes + maskByte + i];
                        }
                    }
                }
                invalid0.select<8, 1>(0)  = (uint8_t) maskBytes[0] & shifter;
                invalid0.select<8, 1>(8)  = (uint8_t) maskBytes[1] & shifter;
                invalid0.select<8, 1>(16) = (uint8_t) maskBytes[2] & shifter;
                invalid0.select<8, 1>(24) = (uint8_t) maskBytes[3] & shifter;
                invalid0.select<8, 1>(32) = (uint8_t) maskBytes[4] & shifter;
                invalid0.select<8, 1>(40) = (uint8_t) maskBytes[5] & shifter;
                invalid0.select<8, 1>(48) = (uint8_t) maskBytes[6] & shifter;
                invalid0.select<8, 1>(56) = (uint8_t) maskBytes[7] & shifter;
            }
            invalid0.merge(1, keyIndex >= kv_len);
        } else {
            invalid0 = 1;
        }

        if (active1) {
            if (mask != nullptr && mask_info.type == GGML_TYPE_I8) {
                simd<uint8_t, 8> maskBytes = 0;
                const uint32_t   maskByte  = kvBegin / 8;
                if ((maskRowBytes & 7u) == 0) {
                    maskBytes = block_load<uint8_t, 8>(mask + row1 * maskRowBytes + maskByte);
                } else {
#pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) {
                        if (maskByte + i < maskRowBytes) {
                            maskBytes[i] = mask[row1 * maskRowBytes + maskByte + i];
                        }
                    }
                }
                invalid1.select<8, 1>(0)  = (uint8_t) maskBytes[0] & shifter;
                invalid1.select<8, 1>(8)  = (uint8_t) maskBytes[1] & shifter;
                invalid1.select<8, 1>(16) = (uint8_t) maskBytes[2] & shifter;
                invalid1.select<8, 1>(24) = (uint8_t) maskBytes[3] & shifter;
                invalid1.select<8, 1>(32) = (uint8_t) maskBytes[4] & shifter;
                invalid1.select<8, 1>(40) = (uint8_t) maskBytes[5] & shifter;
                invalid1.select<8, 1>(48) = (uint8_t) maskBytes[6] & shifter;
                invalid1.select<8, 1>(56) = (uint8_t) maskBytes[7] & shifter;
            }
            invalid1.merge(1, keyIndex >= kv_len);
        } else {
            invalid1 = 1;
        }

        if (mask != nullptr && mask_info.type != GGML_TYPE_I8) {
            invalid0 |= ptl_mask::apply<64>(qkRow0, mask, mask_info, row0, kvBegin, kv_len, token_len, sycl::ext::intel::esimd::detail::log2e);
            invalid1 |= ptl_mask::apply<64>(qkRow1, mask, mask_info, row1, kvBegin, kv_len, token_len, sycl::ext::intel::esimd::detail::log2e);
        }
        qkRow0.merge(FP32_MIN, invalid0);
        qkRow1.merge(FP32_MIN, invalid1);

        float currentMax0 = hmax<float, float, 64>(qkRow0);
        float currentMax1 = hmax<float, float, 64>(qkRow1);
        currentMax0       = currentMax0 > prevMax0 ? currentMax0 : prevMax0;
        currentMax1       = currentMax1 > prevMax1 ? currentMax1 : prevMax1;

        qkRow0 = __ESIMD_NS::exp2<float, 64, float>(qkRow0 - currentMax0);
        qkRow1 = __ESIMD_NS::exp2<float, 64, float>(qkRow1 - currentMax1);
        // Fully masked tiles must contribute exact zero even when both
        // historic/current maxima are FP32_MIN.
        qkRow0.merge(0.0f, invalid0);
        qkRow1.merge(0.0f, invalid1);

        simd<float, 2> compensate;
        if (tile == 0) {
            compensate = 1.0f;
        } else {
            simd<float, 1> compArg0(prevMax0 - currentMax0);
            simd<float, 1> compArg1(prevMax1 - currentMax1);
            compensate[0] = __ESIMD_NS::exp2<float, 1, float>(compArg0)[0];
            compensate[1] = __ESIMD_NS::exp2<float, 1, float>(compArg1)[0];
        }

        runningSum0 = runningSum0 * compensate[0] + sycl::ext::intel::esimd::detail::sum<float, float, 64>(qkRow0);
        runningSum1 = runningSum1 * compensate[1] + sycl::ext::intel::esimd::detail::sum<float, float, 64>(qkRow1);
        prevMax0    = currentMax0;
        prevMax1    = currentMax1;

        // Compensation is the only online-softmax state that must cross
        // work-items every tile. Running sums remain private until exit.
        slm_block_store<float, 2>(slmOffsetState + lid * 2 * sizeof(float), compensate);

        simd<fp16, 64> scoreFp16_0 = qkRow0;
        simd<fp16, 64> scoreFp16_1 = qkRow1;
        const uint32_t sbidx       = lid >> 2;
        const uint32_t siidx       = lid & 0x03;
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 0 * 8 * 16 + 2 * siidx * 16) * sizeof(fp16), scoreFp16_0.select<16, 1>(0));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 0 * 8 * 16 + 2 * siidx * 16 + 16) * sizeof(fp16), scoreFp16_1.select<16, 1>(0));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 1 * 8 * 16 + 2 * siidx * 16) * sizeof(fp16), scoreFp16_0.select<16, 1>(16));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 1 * 8 * 16 + 2 * siidx * 16 + 16) * sizeof(fp16), scoreFp16_1.select<16, 1>(16));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 2 * 8 * 16 + 2 * siidx * 16) * sizeof(fp16), scoreFp16_0.select<16, 1>(32));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 2 * 8 * 16 + 2 * siidx * 16 + 16) * sizeof(fp16), scoreFp16_1.select<16, 1>(32));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 3 * 8 * 16 + 2 * siidx * 16) * sizeof(fp16), scoreFp16_0.select<16, 1>(48));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 3 * 8 * 16 + 2 * siidx * 16 + 16) * sizeof(fp16), scoreFp16_1.select<16, 1>(48));

        // Consume the outstanding V load only after softmax ALU work,
        // then transpose/pair-pack it into the DPAS-B SLM layout.
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            simd<fp16, 32> temp;
            temp.select<16, 2>(0) = vDataTemp0.select<16, 1>(i * 16);
            temp.select<16, 2>(1) = vDataTemp1.select<16, 1>(i * 16);
            slm_block_store<fp16, 32>(slmOffsetV + (lid * 2 * 16 + i * 16 * KV_TILE) * sizeof(fp16), temp);
        }

        // S + compensation + staged V are now consumable by DPAS-SV.
        barrier();

        simd<float, 8>  compensates = slm_block_load<float, 8>(slmOffsetState + hh * 8 * sizeof(float));
        simd<fp16, 128> sData0      = slm_block_load<fp16, 128>(slmOffsetS + (hh * 8 * KV_TILE + 0 * 8 * 16) * sizeof(fp16));
        simd<fp16, 128> sData1      = slm_block_load<fp16, 128>(slmOffsetS + (hh * 8 * KV_TILE + 1 * 8 * 16) * sizeof(fp16));
        simd<fp16, 128> sData2      = slm_block_load<fp16, 128>(slmOffsetS + (hh * 8 * KV_TILE + 2 * 8 * 16) * sizeof(fp16));
        simd<fp16, 128> sData3      = slm_block_load<fp16, 128>(slmOffsetS + (hh * 8 * KV_TILE + 3 * 8 * 16) * sizeof(fp16));

        // -------------------------------------------------------------
        // S @ V. Compensation is interleaved by output 16-column group
        // with DPAS, instead of scaling a 512-float row-major result and
        // then creating two temporary accumulators.
        // -------------------------------------------------------------
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            outAcc0.select<16, 1>(r * 16) *= (float) compensates[r];
        }
        simd<fp16, 256> vData = slm_block_load<fp16, 256>(slmOffsetV + (vv * 32 * KV_TILE + 0 * 16 * 16) * sizeof(fp16));
        outAcc0               = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc0, vData, sData0);
        vData                 = slm_block_load<fp16, 256>(slmOffsetV + (vv * 32 * KV_TILE + 1 * 16 * 16) * sizeof(fp16));
        outAcc0               = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc0, vData, sData1);
        vData                 = slm_block_load<fp16, 256>(slmOffsetV + (vv * 32 * KV_TILE + 2 * 16 * 16) * sizeof(fp16));
        outAcc0               = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc0, vData, sData2);
        vData                 = slm_block_load<fp16, 256>(slmOffsetV + (vv * 32 * KV_TILE + 3 * 16 * 16) * sizeof(fp16));
        outAcc0               = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc0, vData, sData3);

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            outAcc1.select<16, 1>(r * 16) *= (float) compensates[r];
        }
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 32 * KV_TILE + 4 * 16 * 16) * sizeof(fp16));
        outAcc1 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc1, vData, sData0);
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 32 * KV_TILE + 5 * 16 * 16) * sizeof(fp16));
        outAcc1 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc1, vData, sData1);
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 32 * KV_TILE + 6 * 16 * 16) * sizeof(fp16));
        outAcc1 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc1, vData, sData2);
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 32 * KV_TILE + 7 * 16 * 16) * sizeof(fp16));
        outAcc1 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc1, vData, sData3);

        // Protect V/S from the next tile. The last iteration reuses the
        // Protect V/S/state reads from the next tile's K/visibility
        // stores. Keep this barrier on the last computed tile as well:
        // final normalization reuses slmOffsetState immediately after
        // the loop, so omitting it creates a latent state-SLM race.
        barrier();
    }

    // Publish row-private softmax sums exactly once. State SLM is dead,
    // so the same 256B region is reused for final normalization sums.
    simd<float, 2> finalPair;
    finalPair[0] = runningSum0;
    finalPair[1] = runningSum1;
    slm_block_store<float, 2>(slmOffsetState + lid * 2 * sizeof(float), finalPair);
    barrier();

    simd<float, 8> finalSums    = slm_block_load<float, 8>(slmOffsetState + hh * 8 * sizeof(float));
    const uint32_t outputOffset = (queryTileBegin * q_head + h) * HIDDEN;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        simd<float, 32> temp;
        temp.select<16, 1>(0)  = outAcc0.select<16, 1>(i * 16);
        temp.select<16, 1>(16) = outAcc1.select<16, 1>(i * 16);
        if (finalSums[i] != 0.0f) {
            const float invSum = 1.0f / static_cast<float>(finalSums[i]);
            temp *= invSum;
        } else {
            temp = 0.0f;
        }
        const uint32_t outputRow = queryTileBegin + hh * 8 + i;
        if (outputRow < token_len) {
            block_store<float, 32>(reinterpret_cast<float *>(outputs) + outputOffset + (hh * 8 + i) * q_head * HIDDEN + vv * 32, temp);
        }
    }
}

#ifndef GQA128_USE_GRF256
#    define GQA128_USE_GRF256 1
#endif

struct gqa_hidden128_xmx16_kernel {
    uint8_t * query;
    uint8_t * kCache;
    uint8_t * vCache;
    uint8_t * mask;
    uint8_t * outputs;
    uint32_t  token_len;
    uint32_t  kv_len;
    uint32_t  kv_head;
    uint32_t  q_head;
    float     attn_scale;
    ptl_gqa_mask mask_info;

#if GQA128_USE_GRF256
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
        };
    }
#endif

    void operator()(nd_item<2> ndi) const SYCL_ESIMD_KERNEL { gqa_mat_kernel_hidden128_masked_xmx_simd16_opt(query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale, ndi, mask_info); }
};

bool runGQA_mat_hidden128_masked_xmx_simd16(sycl::queue * q, uint8_t * query, uint8_t * kCache, uint8_t * vCache, uint8_t * mask, uint8_t * outputs, uint32_t token_len, uint32_t kv_len, uint32_t kv_head, uint32_t q_head, float attn_scale, ptl_gqa_mask mask_info) {
    try {
        constexpr uint32_t QUERY_TILE   = 64;
        constexpr uint32_t LOCAL_THREAD = 32;
        if (token_len == 0 || kv_len == 0 || kv_head == 0 || q_head == 0) {
            return true;
        }
        const uint32_t          queryTileCount = (token_len + QUERY_TILE - 1) / QUERY_TILE;
        const sycl::nd_range<2> range(sycl::range<2>(LOCAL_THREAD * q_head, queryTileCount), sycl::range<2>(LOCAL_THREAD, 1));
        q->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(range, gqa_hidden128_xmx16_kernel{
                                        query,
                                        kCache,
                                        vCache,
                                        mask,
                                        outputs,
                                        token_len,
                                        kv_len,
                                        kv_head,
                                        q_head,
                                        attn_scale,
                                        mask_info,
                                    });
        });
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }
    return true;
}

ESIMD_INLINE void gqa_mat_kernel_hidden256_masked_xmx_simd16_opt(uint8_t *    query,
                                                                 uint8_t *    kCache,
                                                                 uint8_t *    vCache,
                                                                 uint8_t *    mask,
                                                                 uint8_t *    outputs,
                                                                 uint32_t     token_len,
                                                                 uint32_t     kv_len,
                                                                 uint32_t     kv_head,
                                                                 uint32_t     q_head,
                                                                 float        attn_scale,
                                                                 nd_item<2> & ndi, ptl_gqa_mask mask_info) {
    constexpr uint32_t HIDDEN       = 256;
    constexpr uint32_t QUERY_TILE   = 64;
    constexpr uint32_t KV_TILE      = 64;
    constexpr uint32_t LOCAL_THREAD = 32;

    // -----------------------------------------------------------------
    // SLM lifetime overlay.
    //
    // Startup:
    //   [0, 32768)                         : shuffled Q
    //
    // KV loop (Q is already resident in GRF):
    //   [0, 16384)                         : QK transpose scratch
    //   [16384, 24576)                     : fp16 softmax scores S
    //   [24576, 24832)                     : compensation / final sums
    //   [24832, 57600)                     : staged K, then staged V
    //
    // K/V intentionally overlap the tail of startup-Q storage. A second
    // startup barrier below guarantees every WI has pulled all Q
    // fragments into GRF before the first K store can overwrite them.
    // -----------------------------------------------------------------
    constexpr uint32_t slmOffsetQInit = 0;
    constexpr uint32_t slmOffsetQK    = 0;
    constexpr uint32_t slmOffsetS     = slmOffsetQK + LOCAL_THREAD * 128 * sizeof(float);  // 16 KiB
    constexpr uint32_t slmOffsetState = slmOffsetS + QUERY_TILE * KV_TILE * sizeof(fp16);  // +8 KiB
    constexpr uint32_t slmOffsetV     = slmOffsetState + QUERY_TILE * sizeof(float);       // +256 B
    constexpr uint32_t slmBytes       = slmOffsetV + KV_TILE * HIDDEN * sizeof(fp16);      // 57,600 B
    static_assert(slmOffsetV == 24832, "unexpected hidden256 SLM state layout");
    static_assert(slmBytes == 57600, "unexpected hidden256 optimized SLM size");
    static_assert((slmOffsetV & 0xffu) == 0, "V SLM base should remain 256B aligned");
    __ESIMD_NS::slm_init(slmBytes);

    const uint32_t h              = ndi.get_group(0);
    const uint32_t v              = ndi.get_group(1);
    const uint32_t lid            = ndi.get_local_linear_id();
    const uint32_t hh             = lid & 0x07;  // query 8-row group
    const uint32_t vv             = lid >> 3;    // key/output 16/64-column group
    const uint32_t queryTileBegin = v * QUERY_TILE;
    const uint32_t kvh            = h * kv_head / q_head;
    const uint32_t kvTileCount    = (kv_len + KV_TILE - 1) / KV_TILE;
    const uint32_t maskRowBytes   = (kv_len + 7) / 8;

    constexpr uint32_t inc16Data[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    simd<uint32_t, 16> inc16(inc16Data);
    simd<uint32_t, 64> inc64;
    inc64.select<16, 1>(0)  = inc16;
    inc64.select<16, 1>(16) = inc16 + 16;
    inc64.select<16, 1>(32) = inc16 + 32;
    inc64.select<16, 1>(48) = inc16 + 48;

    // Use exp2, matching the LGRF FlashAttention-style path. Historic
    // maxima are maintained in log2-exponent units throughout.
    const float attnScaleLog2E = attn_scale * sycl::ext::intel::esimd::detail::log2e;

    // -----------------------------------------------------------------
    // Q: global -> fp16 -> SLM shuffle -> long-lived GRF fragments.
    // This preserves the proven DPAS-A layout from the existing kernel.
    // -----------------------------------------------------------------
    const uint32_t     offsetQ   = (queryTileBegin * q_head + h) * HIDDEN;
    simd<fp16, HIDDEN> qDataBuf0 = 0.0f;
    simd<fp16, HIDDEN> qDataBuf1 = 0.0f;
    if (queryTileBegin + lid < token_len) {
        qDataBuf0 = block_load<float, HIDDEN>(reinterpret_cast<float *>(query) + offsetQ + lid * q_head * HIDDEN);
    }
    if (queryTileBegin + lid + 32 < token_len) {
        qDataBuf1 = block_load<float, HIDDEN>(reinterpret_cast<float *>(query) + offsetQ + (lid + 32) * q_head * HIDDEN);
    }

    const uint32_t bidx = lid >> 3;
    const uint32_t iidx = lid & 0x07;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t shuffledOffset = (iidx * 16 + i * 8 * 16 + bidx * 8 * 16 * 16) * sizeof(fp16);
        slm_block_store<fp16, 16>(slmOffsetQInit + shuffledOffset, qDataBuf0.select<16, 1>(i * 16));
        slm_block_store<fp16, 16>(slmOffsetQInit + 32 * HIDDEN * sizeof(fp16) + shuffledOffset, qDataBuf1.select<16, 1>(i * 16));
    }
    barrier();

    simd<fp16, 128> qData0  = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 0 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData1  = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 1 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData2  = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 2 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData3  = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 3 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData4  = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 4 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData5  = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 5 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData6  = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 6 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData7  = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 7 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData8  = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 8 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData9  = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 9 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData10 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 10 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData11 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 11 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData12 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 12 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData13 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 13 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData14 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 14 * 8 * 16) * sizeof(fp16));
    simd<fp16, 128> qData15 = slm_block_load<fp16, 128>(slmOffsetQInit + (hh * 8 * HIDDEN + 15 * 8 * 16) * sizeof(fp16));

    // Q SLM is dead now. After this barrier, QK/S/KV may safely overlay Q.
    barrier();

    // DPAS-native persistent output layout: each accumulator is 8 rows
    // x 16 output columns. This avoids the old temporary acc0..3 plus
    // 32 row-major scatter-adds per KV tile.
    simd<float, 128> outAcc0 = 0.0f;
    simd<float, 128> outAcc1 = 0.0f;
    simd<float, 128> outAcc2 = 0.0f;
    simd<float, 128> outAcc3 = 0.0f;

    // Row-private online-softmax state stays in GRF for the full KV loop.
    float prevMax0    = FP32_MIN;
    float prevMax1    = FP32_MIN;
    float runningSum0 = 0.0f;
    float runningSum1 = 0.0f;

    simd<uint8_t, 8> shifter;
    shifter[0] = 1;
    shifter[1] = 2;
    shifter[2] = 4;
    shifter[3] = 8;
    shifter[4] = 16;
    shifter[5] = 32;
    shifter[6] = 64;
    shifter[7] = 128;

    for (uint32_t tile = 0; tile < kvTileCount; ++tile) {
        const uint32_t kvBegin = tile * KV_TILE;

        // -------------------------------------------------------------
        // Fast fully-masked KV-tile rejection. This is crucial for
        // causal prefill: for a 64-query tile, all future 64-key tiles
        // can be skipped before any K/V traffic or DPAS work.
        //
        // Visible-tile path needs only one dedicated barrier: the K
        // staging barrier below naturally reconverges the WG before
        // state SLM can be reused. A skipped tile uses a second barrier
        // to prevent the next tile from overwriting visibility flags
        // while a slower WI is still reading them.
        // -------------------------------------------------------------
        if (mask != nullptr) {
            bool hasVisible = false;
#pragma unroll
            for (uint32_t rowPart = 0; rowPart < 2; ++rowPart) {
                const uint32_t row = queryTileBegin + lid + rowPart * LOCAL_THREAD;
                if (row < token_len) {
                    const uint32_t maskByte = kvBegin >> 3;
                    if (mask_info.type != GGML_TYPE_I8) {
                        hasVisible |= ptl_mask::visible<64>(mask, mask_info, row, kvBegin, kv_len);
                    } else if (((maskRowBytes & 7u) == 0) && (kvBegin + KV_TILE <= kv_len)) {
                        // Common causal/dense case: one 64-bit-equivalent
                        // vector load covers the whole KV64 tile. 1 bits
                        // mean masked, so != all-ones means some key is visible.
                        simd<uint8_t, 8> bytes = block_load<uint8_t, 8>(mask + row * maskRowBytes + maskByte);
                        const auto       word  = bytes.template bit_cast_view<uint64_t>();
                        hasVisible |= word[0] != ~uint64_t(0);
                    } else {
#pragma unroll
                        for (uint32_t byte = 0; byte < KV_TILE / 8; ++byte) {
                            const uint32_t key = kvBegin + byte * 8;
                            if (key < kv_len) {
                                const uint32_t validBits = (kv_len - key < 8) ? (kv_len - key) : 8;
                                const uint32_t validMask = (validBits == 8) ? 0xffu : ((1u << validBits) - 1u);
                                hasVisible |= (mask[row * maskRowBytes + key / 8] & validMask) != validMask;
                            }
                        }
                    }
                }
            }

            slm_block_store<uint32_t, 1>(slmOffsetState + lid * sizeof(uint32_t), simd<uint32_t, 1>(hasVisible ? 1u : 0u));
            barrier();
            const simd<uint32_t, LOCAL_THREAD> visible     = slm_block_load<uint32_t, LOCAL_THREAD>(slmOffsetState);
            const bool                         tileVisible = hmax<uint32_t, uint32_t, LOCAL_THREAD>(visible) != 0;
            if (!tileVisible) {
                barrier();
                continue;
            }
        }

        // -------------------------------------------------------------
        // Cooperative K staging. This preserves the strong reuse of the
        // original 32-WI mapping: each 64x256 K tile is fetched once per
        // WG (~32 KiB), then shared by the 8 hh work-items that consume
        // the same vv 16-key slice. K and V share the same 32-KiB SLM
        // region because their lifetimes do not overlap.
        // -------------------------------------------------------------
        {
            const uint32_t     kbidx            = lid >> 4;
            const uint32_t     kiidx            = lid & 0x0f;
            simd<uint32_t, 16> scatteredOffsetK = (kvBegin + kbidx * 16 + inc16) * kv_head * HIDDEN + kvh * HIDDEN + kiidx * 16;

            simd<fp16, HIDDEN> kDataTemp0 = 0.0f;
            simd<fp16, HIDDEN> kDataTemp1 = 0.0f;
            if (kvBegin + kbidx * 16 < kv_len) {
                kDataTemp0.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 8, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(
                    reinterpret_cast<uint32_t *>(kCache), scatteredOffsetK * sizeof(fp16), kvBegin + kbidx * 16 + inc16 < kv_len);
            }
            if (kvBegin + 32 + kbidx * 16 < kv_len) {
                kDataTemp1.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 8, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(
                    reinterpret_cast<uint32_t *>(kCache), (scatteredOffsetK + 32 * kv_head * HIDDEN) * sizeof(fp16), kvBegin + 32 + kbidx * 16 + inc16 < kv_len);
            }

            slm_block_store<fp16, HIDDEN>(slmOffsetV + lid * HIDDEN * sizeof(fp16), kDataTemp0);
            slm_block_store<fp16, HIDDEN>(slmOffsetV + (lid + 32) * HIDDEN * sizeof(fp16), kDataTemp1);
        }  // retire K global-load temporaries before DPAS
        barrier();

        // -------------------------------------------------------------
        // Q @ K^T. Load one DPAS-B fragment at a time so K fragment
        // live ranges remain short. Unlike the direct-K experiment,
        // these reads hit SLM and exploit 8-way reuse across hh.
        // -------------------------------------------------------------
        simd<float, 128> qkAcc = 0.0f;
        if (kvBegin + vv * 16 < kv_len) {
#define GQA256_SLM_K_DPAS(N)                                                                                               \
    {                                                                                                                      \
        simd<fp16, 256> kData = slm_block_load<fp16, 256>(slmOffsetV + (vv * 16 * HIDDEN + (N) * 16 * 16) * sizeof(fp16)); \
        qkAcc                 = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData, qData##N);                         \
    }
            GQA256_SLM_K_DPAS(0);
            GQA256_SLM_K_DPAS(1);
            GQA256_SLM_K_DPAS(2);
            GQA256_SLM_K_DPAS(3);
            GQA256_SLM_K_DPAS(4);
            GQA256_SLM_K_DPAS(5);
            GQA256_SLM_K_DPAS(6);
            GQA256_SLM_K_DPAS(7);
            GQA256_SLM_K_DPAS(8);
            GQA256_SLM_K_DPAS(9);
            GQA256_SLM_K_DPAS(10);
            GQA256_SLM_K_DPAS(11);
            GQA256_SLM_K_DPAS(12);
            GQA256_SLM_K_DPAS(13);
            GQA256_SLM_K_DPAS(14);
            GQA256_SLM_K_DPAS(15);
#undef GQA256_SLM_K_DPAS
        }

        // Publish the 8q x 16k DPAS tile for the row-wise softmax
        // transpose. Q storage has already been retired.
        slm_block_store<float, 128>(slmOffsetQK + lid * 128 * sizeof(float), qkAcc);

        // Start V after all K-DPAS reads; keep it in
        // GRF across row-softmax. The persistent DPAS-native output
        // accumulators freed enough peak GRF to make this latency-hiding
        // schedule practical (same idea as the LGRF reference kernel).
        const uint32_t     vIndex0    = kvBegin + lid * 2;
        const uint32_t     vIndex1    = vIndex0 + 1;
        simd<fp16, HIDDEN> vDataTemp0 = 0.0f;
        simd<fp16, HIDDEN> vDataTemp1 = 0.0f;
        if (vIndex0 < kv_len) {
            vDataTemp0 = block_load<fp16, HIDDEN>(reinterpret_cast<fp16 *>(vCache) + (vIndex0 * kv_head + kvh) * HIDDEN);
        }
        if (vIndex1 < kv_len) {
            vDataTemp1 = block_load<fp16, HIDDEN>(reinterpret_cast<fp16 *>(vCache) + (vIndex1 * kv_head + kvh) * HIDDEN);
        }

        // QK must be globally visible here; this also guarantees all K SLM
        // reads are complete before the shared K/V region is overwritten by V.
        barrier();

        // -------------------------------------------------------------
        // Row-wise mask + online softmax. Two query rows per WI.
        // -------------------------------------------------------------
        const uint32_t row0    = queryTileBegin + lid * 2;
        const uint32_t row1    = row0 + 1;
        const bool     active0 = row0 < token_len;
        const bool     active1 = row1 < token_len;

        simd<float, 64> qkRow0;
        simd<float, 64> qkRow1;
        qkRow0.select<16, 1>(0)  = slm_block_load<float, 16>(slmOffsetQK + (0 * 16 * KV_TILE + lid * 32) * sizeof(float));
        qkRow0.select<16, 1>(16) = slm_block_load<float, 16>(slmOffsetQK + (1 * 16 * KV_TILE + lid * 32) * sizeof(float));
        qkRow0.select<16, 1>(32) = slm_block_load<float, 16>(slmOffsetQK + (2 * 16 * KV_TILE + lid * 32) * sizeof(float));
        qkRow0.select<16, 1>(48) = slm_block_load<float, 16>(slmOffsetQK + (3 * 16 * KV_TILE + lid * 32) * sizeof(float));
        qkRow1.select<16, 1>(0)  = slm_block_load<float, 16>(slmOffsetQK + (0 * 16 * KV_TILE + lid * 32 + 16) * sizeof(float));
        qkRow1.select<16, 1>(16) = slm_block_load<float, 16>(slmOffsetQK + (1 * 16 * KV_TILE + lid * 32 + 16) * sizeof(float));
        qkRow1.select<16, 1>(32) = slm_block_load<float, 16>(slmOffsetQK + (2 * 16 * KV_TILE + lid * 32 + 16) * sizeof(float));
        qkRow1.select<16, 1>(48) = slm_block_load<float, 16>(slmOffsetQK + (3 * 16 * KV_TILE + lid * 32 + 16) * sizeof(float));
        qkRow0 *= attnScaleLog2E;
        qkRow1 *= attnScaleLog2E;

        simd<uint32_t, 64> keyIndex = inc64 + kvBegin;
        simd<uint16_t, 64> invalid0 = 0;
        simd<uint16_t, 64> invalid1 = 0;

        if (active0) {
            if (mask != nullptr && mask_info.type == GGML_TYPE_I8) {
                simd<uint8_t, 8> maskBytes = 0;
                const uint32_t   maskByte  = kvBegin / 8;
                // Aligned vector load on the overwhelmingly common
                // kv_len % 64 == 0 case; safe scalar tail otherwise.
                if ((maskRowBytes & 7u) == 0) {
                    maskBytes = block_load<uint8_t, 8>(mask + row0 * maskRowBytes + maskByte);
                } else {
#pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) {
                        if (maskByte + i < maskRowBytes) {
                            maskBytes[i] = mask[row0 * maskRowBytes + maskByte + i];
                        }
                    }
                }
                invalid0.select<8, 1>(0)  = (uint8_t) maskBytes[0] & shifter;
                invalid0.select<8, 1>(8)  = (uint8_t) maskBytes[1] & shifter;
                invalid0.select<8, 1>(16) = (uint8_t) maskBytes[2] & shifter;
                invalid0.select<8, 1>(24) = (uint8_t) maskBytes[3] & shifter;
                invalid0.select<8, 1>(32) = (uint8_t) maskBytes[4] & shifter;
                invalid0.select<8, 1>(40) = (uint8_t) maskBytes[5] & shifter;
                invalid0.select<8, 1>(48) = (uint8_t) maskBytes[6] & shifter;
                invalid0.select<8, 1>(56) = (uint8_t) maskBytes[7] & shifter;
            }
            invalid0.merge(1, keyIndex >= kv_len);
        } else {
            invalid0 = 1;
        }

        if (active1) {
            if (mask != nullptr && mask_info.type == GGML_TYPE_I8) {
                simd<uint8_t, 8> maskBytes = 0;
                const uint32_t   maskByte  = kvBegin / 8;
                if ((maskRowBytes & 7u) == 0) {
                    maskBytes = block_load<uint8_t, 8>(mask + row1 * maskRowBytes + maskByte);
                } else {
#pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) {
                        if (maskByte + i < maskRowBytes) {
                            maskBytes[i] = mask[row1 * maskRowBytes + maskByte + i];
                        }
                    }
                }
                invalid1.select<8, 1>(0)  = (uint8_t) maskBytes[0] & shifter;
                invalid1.select<8, 1>(8)  = (uint8_t) maskBytes[1] & shifter;
                invalid1.select<8, 1>(16) = (uint8_t) maskBytes[2] & shifter;
                invalid1.select<8, 1>(24) = (uint8_t) maskBytes[3] & shifter;
                invalid1.select<8, 1>(32) = (uint8_t) maskBytes[4] & shifter;
                invalid1.select<8, 1>(40) = (uint8_t) maskBytes[5] & shifter;
                invalid1.select<8, 1>(48) = (uint8_t) maskBytes[6] & shifter;
                invalid1.select<8, 1>(56) = (uint8_t) maskBytes[7] & shifter;
            }
            invalid1.merge(1, keyIndex >= kv_len);
        } else {
            invalid1 = 1;
        }

        if (mask != nullptr && mask_info.type != GGML_TYPE_I8) {
            invalid0 |= ptl_mask::apply<64>(qkRow0, mask, mask_info, row0, kvBegin, kv_len, token_len, sycl::ext::intel::esimd::detail::log2e);
            invalid1 |= ptl_mask::apply<64>(qkRow1, mask, mask_info, row1, kvBegin, kv_len, token_len, sycl::ext::intel::esimd::detail::log2e);
        }
        qkRow0.merge(FP32_MIN, invalid0);
        qkRow1.merge(FP32_MIN, invalid1);

        float currentMax0 = hmax<float, float, 64>(qkRow0);
        float currentMax1 = hmax<float, float, 64>(qkRow1);
        currentMax0       = currentMax0 > prevMax0 ? currentMax0 : prevMax0;
        currentMax1       = currentMax1 > prevMax1 ? currentMax1 : prevMax1;

        qkRow0 = __ESIMD_NS::exp2<float, 64, float>(qkRow0 - currentMax0);
        qkRow1 = __ESIMD_NS::exp2<float, 64, float>(qkRow1 - currentMax1);
        // Fully masked tiles must contribute exact zero even when both
        // historic/current maxima are FP32_MIN.
        qkRow0.merge(0.0f, invalid0);
        qkRow1.merge(0.0f, invalid1);

        simd<float, 2> compensate;
        if (tile == 0) {
            compensate = 1.0f;
        } else {
            simd<float, 1> compArg0(prevMax0 - currentMax0);
            simd<float, 1> compArg1(prevMax1 - currentMax1);
            compensate[0] = __ESIMD_NS::exp2<float, 1, float>(compArg0)[0];
            compensate[1] = __ESIMD_NS::exp2<float, 1, float>(compArg1)[0];
        }

        runningSum0 = runningSum0 * compensate[0] + sycl::ext::intel::esimd::detail::sum<float, float, 64>(qkRow0);
        runningSum1 = runningSum1 * compensate[1] + sycl::ext::intel::esimd::detail::sum<float, float, 64>(qkRow1);
        prevMax0    = currentMax0;
        prevMax1    = currentMax1;

        // Compensation is the only online-softmax state that must cross
        // work-items every tile. Running sums remain private until exit.
        slm_block_store<float, 2>(slmOffsetState + lid * 2 * sizeof(float), compensate);

        simd<fp16, 64> scoreFp16_0 = qkRow0;
        simd<fp16, 64> scoreFp16_1 = qkRow1;
        const uint32_t sbidx       = lid >> 2;
        const uint32_t siidx       = lid & 0x03;
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 0 * 8 * 16 + 2 * siidx * 16) * sizeof(fp16), scoreFp16_0.select<16, 1>(0));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 0 * 8 * 16 + 2 * siidx * 16 + 16) * sizeof(fp16), scoreFp16_1.select<16, 1>(0));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 1 * 8 * 16 + 2 * siidx * 16) * sizeof(fp16), scoreFp16_0.select<16, 1>(16));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 1 * 8 * 16 + 2 * siidx * 16 + 16) * sizeof(fp16), scoreFp16_1.select<16, 1>(16));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 2 * 8 * 16 + 2 * siidx * 16) * sizeof(fp16), scoreFp16_0.select<16, 1>(32));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 2 * 8 * 16 + 2 * siidx * 16 + 16) * sizeof(fp16), scoreFp16_1.select<16, 1>(32));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 3 * 8 * 16 + 2 * siidx * 16) * sizeof(fp16), scoreFp16_0.select<16, 1>(48));
        slm_block_store<fp16, 16>(slmOffsetS + (sbidx * 8 * KV_TILE + 3 * 8 * 16 + 2 * siidx * 16 + 16) * sizeof(fp16), scoreFp16_1.select<16, 1>(48));

        // Consume the outstanding V load only after softmax ALU work,
        // then transpose/pair-pack it into the DPAS-B SLM layout.
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            simd<fp16, 32> temp;
            temp.select<16, 2>(0) = vDataTemp0.select<16, 1>(i * 16);
            temp.select<16, 2>(1) = vDataTemp1.select<16, 1>(i * 16);
            slm_block_store<fp16, 32>(slmOffsetV + (lid * 2 * 16 + i * 16 * KV_TILE) * sizeof(fp16), temp);
        }

        // S + compensation + staged V are now consumable by DPAS-SV.
        barrier();

        simd<float, 8>  compensates = slm_block_load<float, 8>(slmOffsetState + hh * 8 * sizeof(float));
        simd<fp16, 128> sData0      = slm_block_load<fp16, 128>(slmOffsetS + (hh * 8 * KV_TILE + 0 * 8 * 16) * sizeof(fp16));
        simd<fp16, 128> sData1      = slm_block_load<fp16, 128>(slmOffsetS + (hh * 8 * KV_TILE + 1 * 8 * 16) * sizeof(fp16));
        simd<fp16, 128> sData2      = slm_block_load<fp16, 128>(slmOffsetS + (hh * 8 * KV_TILE + 2 * 8 * 16) * sizeof(fp16));
        simd<fp16, 128> sData3      = slm_block_load<fp16, 128>(slmOffsetS + (hh * 8 * KV_TILE + 3 * 8 * 16) * sizeof(fp16));

        // -------------------------------------------------------------
        // S @ V. Compensation is interleaved by output 16-column group
        // with DPAS, instead of scaling a 512-float row-major result and
        // then creating four additional temporary accumulators.
        // -------------------------------------------------------------
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            outAcc0.select<16, 1>(r * 16) *= (float) compensates[r];
        }
        simd<fp16, 256> vData = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 0 * 16 * 16) * sizeof(fp16));
        outAcc0               = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc0, vData, sData0);
        vData                 = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 1 * 16 * 16) * sizeof(fp16));
        outAcc0               = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc0, vData, sData1);
        vData                 = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 2 * 16 * 16) * sizeof(fp16));
        outAcc0               = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc0, vData, sData2);
        vData                 = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 3 * 16 * 16) * sizeof(fp16));
        outAcc0               = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc0, vData, sData3);

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            outAcc1.select<16, 1>(r * 16) *= (float) compensates[r];
        }
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 4 * 16 * 16) * sizeof(fp16));
        outAcc1 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc1, vData, sData0);
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 5 * 16 * 16) * sizeof(fp16));
        outAcc1 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc1, vData, sData1);
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 6 * 16 * 16) * sizeof(fp16));
        outAcc1 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc1, vData, sData2);
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 7 * 16 * 16) * sizeof(fp16));
        outAcc1 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc1, vData, sData3);

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            outAcc2.select<16, 1>(r * 16) *= (float) compensates[r];
        }
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 8 * 16 * 16) * sizeof(fp16));
        outAcc2 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc2, vData, sData0);
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 9 * 16 * 16) * sizeof(fp16));
        outAcc2 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc2, vData, sData1);
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 10 * 16 * 16) * sizeof(fp16));
        outAcc2 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc2, vData, sData2);
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 11 * 16 * 16) * sizeof(fp16));
        outAcc2 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc2, vData, sData3);

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            outAcc3.select<16, 1>(r * 16) *= (float) compensates[r];
        }
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 12 * 16 * 16) * sizeof(fp16));
        outAcc3 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc3, vData, sData0);
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 13 * 16 * 16) * sizeof(fp16));
        outAcc3 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc3, vData, sData1);
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 14 * 16 * 16) * sizeof(fp16));
        outAcc3 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc3, vData, sData2);
        vData   = slm_block_load<fp16, 256>(slmOffsetV + (vv * 64 * KV_TILE + 15 * 16 * 16) * sizeof(fp16));
        outAcc3 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc3, vData, sData3);

        // Protect V/S from the next tile. The last iteration reuses the
        // Protect V/S/state reads from the next tile's K/visibility
        // stores. Keep this barrier on the last computed tile as well:
        // final normalization reuses slmOffsetState immediately after
        // the loop, so omitting it creates a latent state-SLM race.
        barrier();
    }

    // Publish row-private softmax sums exactly once. State SLM is dead,
    // so the same 256B region is reused for final normalization sums.
    simd<float, 2> finalPair;
    finalPair[0] = runningSum0;
    finalPair[1] = runningSum1;
    slm_block_store<float, 2>(slmOffsetState + lid * 2 * sizeof(float), finalPair);
    barrier();

    simd<float, 8> finalSums    = slm_block_load<float, 8>(slmOffsetState + hh * 8 * sizeof(float));
    const uint32_t outputOffset = (queryTileBegin * q_head + h) * HIDDEN;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        simd<float, 64> temp;
        temp.select<16, 1>(0)  = outAcc0.select<16, 1>(i * 16);
        temp.select<16, 1>(16) = outAcc1.select<16, 1>(i * 16);
        temp.select<16, 1>(32) = outAcc2.select<16, 1>(i * 16);
        temp.select<16, 1>(48) = outAcc3.select<16, 1>(i * 16);
        if (finalSums[i] != 0.0f) {
            const float invSum = 1.0f / static_cast<float>(finalSums[i]);
            temp *= invSum;
        } else {
            temp = 0.0f;
        }
        const uint32_t outputRow = queryTileBegin + hh * 8 + i;
        if (outputRow < token_len) {
            block_store<float, 64>(reinterpret_cast<float *>(outputs) + outputOffset + (hh * 8 + i) * q_head * HIDDEN + vv * 64, temp);
        }
    }
}

struct gqa_hidden256_xmx16_kernel {
    uint8_t * query;
    uint8_t * kCache;
    uint8_t * vCache;
    uint8_t * mask;
    uint8_t * outputs;
    uint32_t  token_len;
    uint32_t  kv_len;
    uint32_t  kv_head;
    uint32_t  q_head;
    float     attn_scale;
    ptl_gqa_mask mask_info;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
        };
    }

    void operator()(nd_item<2> ndi) const SYCL_ESIMD_KERNEL { gqa_mat_kernel_hidden256_masked_xmx_simd16_opt(query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale, ndi, mask_info); }
};

bool runGQA_mat_hidden256_masked_xmx_simd16(sycl::queue * q, uint8_t * query, uint8_t * kCache, uint8_t * vCache, uint8_t * mask, uint8_t * outputs, uint32_t token_len, uint32_t kv_len, uint32_t kv_head, uint32_t q_head, float attn_scale, ptl_gqa_mask mask_info) {
    try {
        constexpr uint32_t QUERY_TILE   = 64;
        constexpr uint32_t LOCAL_THREAD = 32;

        if (token_len == 0 || kv_len == 0 || kv_head == 0 || q_head == 0) {
            return true;
        }

        const uint32_t          queryTileCount = (token_len + QUERY_TILE - 1) / QUERY_TILE;
        const sycl::nd_range<2> range(sycl::range<2>(LOCAL_THREAD * q_head, queryTileCount), sycl::range<2>(LOCAL_THREAD, 1));

        q->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(range, gqa_hidden256_xmx16_kernel{
                                        query,
                                        kCache,
                                        vCache,
                                        mask,
                                        outputs,
                                        token_len,
                                        kv_len,
                                        kv_head,
                                        q_head,
                                        attn_scale,
                                        mask_info,
                                    });
        });
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }

    return true;
}

template <bool GroupedDecode, uint32_t QueryGroupRows = 8, bool Block2DKV = false>
ESIMD_INLINE void gqa_mat_kernel_hidden512_masked_xmx_simd16_opt(uint8_t *    query,
                                                                 uint8_t *    kCache,
                                                                 uint8_t *    vCache,
                                                                 uint8_t *    mask,
                                                                 uint8_t *    outputs,
                                                                 uint32_t     token_len,
                                                                 uint32_t     kv_len,
                                                                 uint32_t     kv_head,
                                                                 uint32_t     q_head,
                                                                 float        attn_scale,
                                                                 nd_item<2> & ndi, ptl_gqa_mask mask_info, float * partials = nullptr) {
    // hidden512 redesign for B390:
    //   - 32 WI only, so GRF256 is legal and the whole WG stays in one
    //     synchronization domain.
    //   - Q32 x K64 tile.
    //   - QK depth reduction is two hidden256 phases instead of four
    //     hidden128 partials.
    //   - one query row per WI during softmax.
    //   - active WIs own QueryGroupRows query rows x 32 output columns per V half.
    //   - all 32 WIs cooperate on K/V staging.
    constexpr uint32_t HIDDEN       = 512;
    constexpr uint32_t HALF         = 256;
    constexpr uint32_t QUERY_TILE   = 32;
    constexpr uint32_t KV_TILE      = 64;
    constexpr uint32_t LOCAL_THREAD = 32;
    constexpr uint32_t QUERY_FRAG   = QueryGroupRows * 16;
    static_assert(QueryGroupRows == 8 || (GroupedDecode && QueryGroupRows == 2));
    const uint32_t query_rows = GroupedDecode ? q_head / kv_head : token_len;

    // SLM lifetime overlay.
    // Startup:
    //   [0, 16KiB)          one Q32 x hidden256 half (reused for Q half1)
    // KV loop:
    //   [0, 8KiB)           QK partial/final: 4 q-groups x 4 key-groups x 8x16 fp32
    //   [8, 12KiB)          fp16 S: Q32 x K64
    //   [12, 12.25KiB)      visibility / compensation / final sums
    //   [12.25, 44.25KiB)   one K64/V64 x hidden256 half
    constexpr uint32_t slmOffsetQInit = 0;
    constexpr uint32_t slmOffsetQK    = 0;
    constexpr uint32_t slmOffsetS     = slmOffsetQK + 16 * 128 * sizeof(float);            // 8192
    constexpr uint32_t slmOffsetState = slmOffsetS + QUERY_TILE * KV_TILE * sizeof(fp16);  // 12288
    constexpr uint32_t slmOffsetKV    = slmOffsetState + 256;                              // 12544, 256B aligned
    constexpr uint32_t slmBytes       = slmOffsetKV + KV_TILE * HALF * sizeof(fp16);       // 45312
    static_assert(slmOffsetS == 8192, "unexpected hidden512 QK SLM size");
    static_assert(slmOffsetState == 12288, "unexpected hidden512 S layout");
    static_assert(slmOffsetKV == 12544, "unexpected hidden512 KV base");
    static_assert(slmBytes == 45312, "unexpected hidden512 32-WI SLM size");
    static_assert((slmOffsetKV & 0xffu) == 0, "hidden512 KV base must be 256B aligned");
    __ESIMD_NS::slm_init(slmBytes);

    constexpr bool split_major   = GroupedDecode && QueryGroupRows == 2;
    const uint32_t qh             = split_major ? ndi.get_group(1) : ndi.get_group(0);
    const uint32_t split_index    = split_major ? ndi.get_group(0) : ndi.get_group(1);
    const uint32_t split_count    = split_major ? ndi.get_group_range(0) : ndi.get_group_range(1);
    const uint32_t queryTileBegin = GroupedDecode ? 0 : ndi.get_group(1) * QUERY_TILE;
    const uint32_t lid            = ndi.get_local_linear_id();
    const uint32_t qGroup         = lid >> 3;     // 0..3, each group owns 8 query rows
    const uint32_t slot           = lid & 0x07;   // 0..7
    const uint32_t keyGroup       = slot & 0x03;  // QK role: 0..3, 16 keys each
    const uint32_t depthHalf      = slot >> 2;    // QK role: 0/1, hidden256 half
    const uint32_t rowInGroup     = slot;         // SV role: output owner 0..7
    const uint32_t kvh            = GroupedDecode ? qh : qh * kv_head / q_head;
    const uint32_t kvTileCount    = (kv_len + KV_TILE - 1) / KV_TILE;
    const uint32_t maskRowBytes   = (kv_len + 7) / 8;
    const float    attnScaleLog2E = attn_scale * sycl::ext::intel::esimd::detail::log2e;
    const uint32_t cache_pitch    = kv_head * HIDDEN * sizeof(fp16);
    const auto     cache_policy  = properties{ cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached> };

    constexpr uint32_t inc16Data[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    simd<uint32_t, 16> inc16(inc16Data);
    simd<uint32_t, 64> inc64;
    inc64.select<16, 1>(0)  = inc16;
    inc64.select<16, 1>(16) = inc16 + 16;
    inc64.select<16, 1>(32) = inc16 + 32;
    inc64.select<16, 1>(48) = inc16 + 48;

    simd<uint8_t, 8> shifter;
    shifter[0] = 1;
    shifter[1] = 2;
    shifter[2] = 4;
    shifter[3] = 8;
    shifter[4] = 16;
    shifter[5] = 32;
    shifter[6] = 64;
    shifter[7] = 128;

    // Each WI retains only the Q hidden256 half needed by its QK role.
    // That keeps the long-lived Q footprint at the proven hidden256 level.
    simd<fp16, QUERY_FRAG> qData0 = 0.0f, qData1 = 0.0f, qData2 = 0.0f, qData3 = 0.0f;
    simd<fp16, QUERY_FRAG> qData4 = 0.0f, qData5 = 0.0f, qData6 = 0.0f, qData7 = 0.0f;
    simd<fp16, QUERY_FRAG> qData8 = 0.0f, qData9 = 0.0f, qData10 = 0.0f, qData11 = 0.0f;
    simd<fp16, QUERY_FRAG> qData12 = 0.0f, qData13 = 0.0f, qData14 = 0.0f, qData15 = 0.0f;

#define GQA512_32_STAGE_Q_HALF(DEPTH_BASE)                                                                                   \
    do {                                                                                                                     \
        const uint32_t   qRow = queryTileBegin + lid;                                                                        \
        simd<fp16, HALF> qBuf = 0.0f;                                                                                        \
        if (qRow < query_rows) {                                                                                              \
            const uint32_t qIndex = GroupedDecode ? qh * query_rows + qRow : qRow * q_head + qh;                       \
            qBuf = block_load<float, HALF>(reinterpret_cast<float *>(query) + qIndex * HIDDEN + (DEPTH_BASE));          \
        }                                                                                                                    \
        _Pragma("unroll") for (int qi = 0; qi < 16; ++qi) {                                                                  \
            const uint32_t off = (qGroup * 16 * 128 + qi * 128 + rowInGroup * 16) * sizeof(fp16);                            \
            slm_block_store<fp16, 16>(slmOffsetQInit + off, qBuf.select<16, 1>(qi * 16));                                    \
        }                                                                                                                    \
    } while (0)

#define GQA512_32_LOAD_Q_FRAGS()                                                           \
    do {                                                                                   \
        const uint32_t qBase = slmOffsetQInit + qGroup * 16 * 128 * sizeof(fp16);          \
        qData0               = slm_block_load<fp16, QUERY_FRAG>(qBase + 0 * 128 * sizeof(fp16));  \
        qData1               = slm_block_load<fp16, QUERY_FRAG>(qBase + 1 * 128 * sizeof(fp16));  \
        qData2               = slm_block_load<fp16, QUERY_FRAG>(qBase + 2 * 128 * sizeof(fp16));  \
        qData3               = slm_block_load<fp16, QUERY_FRAG>(qBase + 3 * 128 * sizeof(fp16));  \
        qData4               = slm_block_load<fp16, QUERY_FRAG>(qBase + 4 * 128 * sizeof(fp16));  \
        qData5               = slm_block_load<fp16, QUERY_FRAG>(qBase + 5 * 128 * sizeof(fp16));  \
        qData6               = slm_block_load<fp16, QUERY_FRAG>(qBase + 6 * 128 * sizeof(fp16));  \
        qData7               = slm_block_load<fp16, QUERY_FRAG>(qBase + 7 * 128 * sizeof(fp16));  \
        qData8               = slm_block_load<fp16, QUERY_FRAG>(qBase + 8 * 128 * sizeof(fp16));  \
        qData9               = slm_block_load<fp16, QUERY_FRAG>(qBase + 9 * 128 * sizeof(fp16));  \
        qData10              = slm_block_load<fp16, QUERY_FRAG>(qBase + 10 * 128 * sizeof(fp16)); \
        qData11              = slm_block_load<fp16, QUERY_FRAG>(qBase + 11 * 128 * sizeof(fp16)); \
        qData12              = slm_block_load<fp16, QUERY_FRAG>(qBase + 12 * 128 * sizeof(fp16)); \
        qData13              = slm_block_load<fp16, QUERY_FRAG>(qBase + 13 * 128 * sizeof(fp16)); \
        qData14              = slm_block_load<fp16, QUERY_FRAG>(qBase + 14 * 128 * sizeof(fp16)); \
        qData15              = slm_block_load<fp16, QUERY_FRAG>(qBase + 15 * 128 * sizeof(fp16)); \
    } while (0)

    // Stage/load Q half0 and half1 sequentially through the same 16KiB SLM.
    GQA512_32_STAGE_Q_HALF(0);
    barrier();
    if (depthHalf == 0 && (!GroupedDecode || qGroup == 0)) {
        GQA512_32_LOAD_Q_FRAGS();
    }
    barrier();

    GQA512_32_STAGE_Q_HALF(256);
    barrier();
    if (depthHalf == 1 && (!GroupedDecode || qGroup == 0)) {
        GQA512_32_LOAD_Q_FRAGS();
    }
    barrier();

#undef GQA512_32_STAGE_Q_HALF
#undef GQA512_32_LOAD_Q_FRAGS

    // Four persistent FP32 DPAS accumulators cover the complete D512.
    simd<float, QUERY_FRAG> outAcc0 = 0.0f;  // hidden[  0:256], slot*32 + [ 0:16]
    simd<float, QUERY_FRAG> outAcc1 = 0.0f;  // hidden[  0:256], slot*32 + [16:32]
    simd<float, QUERY_FRAG> outAcc2 = 0.0f;  // hidden[256:512], slot*32 + [ 0:16]
    simd<float, QUERY_FRAG> outAcc3 = 0.0f;  // hidden[256:512], slot*32 + [16:32]

    // One query row per WI owns one online-softmax state.
    float prevMax    = FP32_MIN;
    float runningSum = 0.0f;
    bool  haveState  = false;

#define GQA512_32_STAGE_K_HALF(DEPTH_BASE)                                                                                                                                                                                        \
    do {                                                                                                                                                                                                                          \
        const uint32_t     kbidx = lid >> 4;                                                                                                                                                                                      \
        const uint32_t     kiidx = lid & 0x0f;                                                                                                                                                                                    \
        const uint32_t     kcol  = (kvh * HIDDEN + (DEPTH_BASE) + kiidx * 16) / 2;                                                                                                                                                  \
        simd<uint32_t, 16> koff  = (kvBegin + kbidx * 16 + inc16) * kv_head * HIDDEN + kvh * HIDDEN + (DEPTH_BASE) + kiidx * 16;                                                                                                  \
        simd<fp16, HALF>   kt0   = 0.0f;                                                                                                                                                                                          \
        simd<fp16, HALF>   kt1   = 0.0f;                                                                                                                                                                                          \
        if (kvBegin + kbidx * 16 < kv_len) {                                                                                                                                                                                      \
            if constexpr (Block2DKV) {                                                                                                                                                                                           \
                if (kvBegin + kbidx * 16 + 16 <= kv_len) {                                                                                                                                                                       \
                    kt0.template bit_cast_view<uint32_t>() = load_2d<uint32_t, 8, 16, 1, true, false>(reinterpret_cast<uint32_t *>(kCache), cache_pitch - 1, kv_len - 1, cache_pitch - 1, kcol, kvBegin + kbidx * 16, cache_policy); \
                } else {                                                                                                                                                                                                        \
                    kt0.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 8, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(reinterpret_cast<uint32_t *>(kCache), koff * sizeof(fp16), kvBegin + kbidx * 16 + inc16 < kv_len); \
                }                                                                                                                                                                                                               \
            } else {                                                                                                                                                                                                            \
                kt0.template bit_cast_view<uint32_t>() =                                                                                                                                                                              \
                    __ESIMD_ENS::lsc_gather<uint32_t, 8, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(reinterpret_cast<uint32_t *>(kCache), koff * sizeof(fp16), kvBegin + kbidx * 16 + inc16 < kv_len); \
            }                                                                                                                                                                                                                   \
        }                                                                                                                                                                                                                         \
        if (kvBegin + 32 + kbidx * 16 < kv_len) {                                                                                                                                                                                 \
            if constexpr (Block2DKV) {                                                                                                                                                                                           \
                if (kvBegin + 32 + kbidx * 16 + 16 <= kv_len) {                                                                                                                                                                  \
                    kt1.template bit_cast_view<uint32_t>() = load_2d<uint32_t, 8, 16, 1, true, false>(reinterpret_cast<uint32_t *>(kCache), cache_pitch - 1, kv_len - 1, cache_pitch - 1, kcol, kvBegin + 32 + kbidx * 16, cache_policy); \
                } else {                                                                                                                                                                                                        \
                    kt1.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 8, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(reinterpret_cast<uint32_t *>(kCache), (koff + 32 * kv_head * HIDDEN) * sizeof(fp16), kvBegin + 32 + kbidx * 16 + inc16 < kv_len); \
                }                                                                                                                                                                                                               \
            } else {                                                                                                                                                                                                            \
                kt1.template bit_cast_view<uint32_t>() = __ESIMD_ENS::lsc_gather<uint32_t, 8, __ESIMD_ENS::lsc_data_size::u32, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached, 16, uint32_t>(                       \
                    reinterpret_cast<uint32_t *>(kCache), (koff + 32 * kv_head * HIDDEN) * sizeof(fp16), kvBegin + 32 + kbidx * 16 + inc16 < kv_len); \
            }                                                                                                                                                                                                                   \
        }                                                                                                                                                                                                                         \
        slm_block_store<fp16, HALF>(slmOffsetKV + lid * HALF * sizeof(fp16), kt0);                                                                                                                                                \
        slm_block_store<fp16, HALF>(slmOffsetKV + (lid + 32) * HALF * sizeof(fp16), kt1);                                                                                                                                         \
    } while (0)

#define GQA512_32_DPAS_QK(ACC)                                                                                 \
    do {                                                                                                       \
        simd<fp16, 256> kd;                                                                                    \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 0 * 16 * 16) * sizeof(fp16));  \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData0);                                  \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 1 * 16 * 16) * sizeof(fp16));  \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData1);                                  \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 2 * 16 * 16) * sizeof(fp16));  \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData2);                                  \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 3 * 16 * 16) * sizeof(fp16));  \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData3);                                  \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 4 * 16 * 16) * sizeof(fp16));  \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData4);                                  \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 5 * 16 * 16) * sizeof(fp16));  \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData5);                                  \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 6 * 16 * 16) * sizeof(fp16));  \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData6);                                  \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 7 * 16 * 16) * sizeof(fp16));  \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData7);                                  \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 8 * 16 * 16) * sizeof(fp16));  \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData8);                                  \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 9 * 16 * 16) * sizeof(fp16));  \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData9);                                  \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 10 * 16 * 16) * sizeof(fp16)); \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData10);                                 \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 11 * 16 * 16) * sizeof(fp16)); \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData11);                                 \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 12 * 16 * 16) * sizeof(fp16)); \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData12);                                 \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 13 * 16 * 16) * sizeof(fp16)); \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData13);                                 \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 14 * 16 * 16) * sizeof(fp16)); \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData14);                                 \
        kd    = slm_block_load<fp16, 256>(slmOffsetKV + (keyGroup * 16 * HALF + 15 * 16 * 16) * sizeof(fp16)); \
        (ACC) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC), kd, qData15);                                 \
    } while (0)

#define GQA512_32_STAGE_V_HALF(DEPTH_BASE)                                                                                  \
    do {                                                                                                                    \
        if constexpr (Block2DKV) {                                                                                          \
            const uint32_t col_group = lid & 15;                                                                             \
            const uint32_t key_group = lid >> 4;                                                                             \
            const uint32_t vcol      = kvh * HIDDEN + (DEPTH_BASE) + col_group * 16;                                               \
            _Pragma("unroll") for (uint32_t batch = 0; batch < 2; ++batch) {                                                \
                const uint32_t  first  = kvBegin + (key_group + batch * 2) * 16;                                               \
                simd<fp16, 256> packed = 0.0f;                                                                               \
                if (first + 16 <= kv_len) {                                                                                  \
                    packed = load_2d<fp16, 16, 16, 1, false, true>(reinterpret_cast<fp16 *>(vCache), cache_pitch - 1, kv_len - 1, cache_pitch - 1, vcol, first, cache_policy); \
                } else {                                                                                                    \
                    _Pragma("unroll") for (uint32_t pair = 0; pair < 8; ++pair) {                                           \
                        const uint32_t key = first + pair * 2;                                                               \
                        simd<fp16, 16> v0 = 0.0f, v1 = 0.0f;                                                                \
                        if (key < kv_len) {                                                                                 \
                            v0 = block_load<fp16, 16>(reinterpret_cast<fp16 *>(vCache) + (key * kv_head + kvh) * HIDDEN + (DEPTH_BASE) + col_group * 16); \
                        }                                                                                                   \
                        if (key + 1 < kv_len) {                                                                             \
                            v1 = block_load<fp16, 16>(reinterpret_cast<fp16 *>(vCache) + ((key + 1) * kv_head + kvh) * HIDDEN + (DEPTH_BASE) + col_group * 16); \
                        }                                                                                                   \
                        packed.template select<16, 2>(pair * 32)     = v0;                                                      \
                        packed.template select<16, 2>(pair * 32 + 1) = v1;                                                  \
                    }                                                                                                       \
                }                                                                                                           \
                slm_block_store<fp16, 256>(slmOffsetKV + (col_group * 4 + key_group + batch * 2) * 256 * sizeof(fp16), packed); \
            }                                                                                                               \
        } else {                                                                                                            \
            const uint32_t   vk0 = kvBegin + lid * 2;                                                                           \
            const uint32_t   vk1 = vk0 + 1;                                                                                     \
            simd<fp16, HALF> vr0 = 0.0f;                                                                                        \
            simd<fp16, HALF> vr1 = 0.0f;                                                                                        \
            if (vk0 < kv_len) {                                                                                                 \
                vr0 = block_load<fp16, HALF>(reinterpret_cast<fp16 *>(vCache) + (vk0 * kv_head + kvh) * HIDDEN + (DEPTH_BASE)); \
            }                                                                                                                   \
            if (vk1 < kv_len) {                                                                                                 \
                vr1 = block_load<fp16, HALF>(reinterpret_cast<fp16 *>(vCache) + (vk1 * kv_head + kvh) * HIDDEN + (DEPTH_BASE)); \
            }                                                                                                                   \
            _Pragma("unroll") for (int vi = 0; vi < 16; ++vi) {                                                                 \
                simd<fp16, 32> vp;                                                                                              \
                vp.select<16, 2>(0) = vr0.select<16, 1>(vi * 16);                                                               \
                vp.select<16, 2>(1) = vr1.select<16, 1>(vi * 16);                                                               \
                slm_block_store<fp16, 32>(slmOffsetKV + (lid * 2 * 16 + vi * 16 * KV_TILE) * sizeof(fp16), vp);                 \
            }                                                                                                                   \
        }                                                                                                                   \
    } while (0)

#define GQA512_32_SV_HALF(ACC0, ACC1, RESCALE)                                                                 \
    do {                                                                                                       \
        simd<float, 8>  comps = slm_block_load<float, 8>(slmOffsetState + qGroup * 8 * sizeof(float));         \
        simd<fp16, QUERY_FRAG> sd0 = slm_block_load<fp16, QUERY_FRAG>(slmOffsetS + (qGroup * 4 + 0) * 128 * sizeof(fp16)); \
        simd<fp16, QUERY_FRAG> sd1 = slm_block_load<fp16, QUERY_FRAG>(slmOffsetS + (qGroup * 4 + 1) * 128 * sizeof(fp16)); \
        simd<fp16, QUERY_FRAG> sd2 = slm_block_load<fp16, QUERY_FRAG>(slmOffsetS + (qGroup * 4 + 2) * 128 * sizeof(fp16)); \
        simd<fp16, QUERY_FRAG> sd3 = slm_block_load<fp16, QUERY_FRAG>(slmOffsetS + (qGroup * 4 + 3) * 128 * sizeof(fp16)); \
        if (RESCALE) {                                                                                        \
            _Pragma("unroll") for (uint32_t rr = 0; rr < QueryGroupRows; ++rr) {                                                 \
                (ACC0).template select<16, 1>(rr * 16) *= (float) comps[rr];                                            \
                (ACC1).template select<16, 1>(rr * 16) *= (float) comps[rr];                                            \
            }                                                                                                 \
        }                                                                                                      \
        const uint32_t  colBlock0 = slot * 2;                                                                  \
        const uint32_t  colBlock1 = colBlock0 + 1;                                                             \
        simd<fp16, 256> vd;                                                                                    \
        vd     = slm_block_load<fp16, 256>(slmOffsetKV + (colBlock0 * 4 + 0) * 16 * 16 * sizeof(fp16));        \
        (ACC0) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC0), vd, sd0);                                   \
        vd     = slm_block_load<fp16, 256>(slmOffsetKV + (colBlock0 * 4 + 1) * 16 * 16 * sizeof(fp16));        \
        (ACC0) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC0), vd, sd1);                                   \
        vd     = slm_block_load<fp16, 256>(slmOffsetKV + (colBlock0 * 4 + 2) * 16 * 16 * sizeof(fp16));        \
        (ACC0) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC0), vd, sd2);                                   \
        vd     = slm_block_load<fp16, 256>(slmOffsetKV + (colBlock0 * 4 + 3) * 16 * 16 * sizeof(fp16));        \
        (ACC0) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC0), vd, sd3);                                   \
        vd     = slm_block_load<fp16, 256>(slmOffsetKV + (colBlock1 * 4 + 0) * 16 * 16 * sizeof(fp16));        \
        (ACC1) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC1), vd, sd0);                                   \
        vd     = slm_block_load<fp16, 256>(slmOffsetKV + (colBlock1 * 4 + 1) * 16 * 16 * sizeof(fp16));        \
        (ACC1) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC1), vd, sd1);                                   \
        vd     = slm_block_load<fp16, 256>(slmOffsetKV + (colBlock1 * 4 + 2) * 16 * 16 * sizeof(fp16));        \
        (ACC1) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC1), vd, sd2);                                   \
        vd     = slm_block_load<fp16, 256>(slmOffsetKV + (colBlock1 * 4 + 3) * 16 * 16 * sizeof(fp16));        \
        (ACC1) = xmx::dpas<8, QueryGroupRows, float, float, fp16, fp16>((ACC1), vd, sd3);                                   \
    } while (0)

    for (uint32_t tile = GroupedDecode ? split_index : 0; tile < kvTileCount; tile += GroupedDecode ? split_count : 1) {
        const uint32_t kvBegin = tile * KV_TILE;

        // Whole-KV64 tile rejection. Preserve the fixed safe mask path:
        // vector load only when every row start remains 8-byte aligned;
        // otherwise use scalar bytes (critical for cases such as kv_len=65).
        if (mask != nullptr) {
            bool           hasVisible = false;
            const uint32_t row        = GroupedDecode ? 0 : queryTileBegin + lid;
            if (queryTileBegin + lid < query_rows) {
                const uint32_t maskByte = kvBegin >> 3;
                if (mask_info.type != GGML_TYPE_I8) {
                    hasVisible = ptl_mask::visible<64>(mask, mask_info, row, kvBegin, kv_len);
                } else if (((maskRowBytes & 7u) == 0) && (kvBegin + KV_TILE <= kv_len)) {
                    simd<uint8_t, 8> bytes = block_load<uint8_t, 8>(mask + row * maskRowBytes + maskByte);
                    const auto       word  = bytes.template bit_cast_view<uint64_t>();
                    hasVisible             = word[0] != ~uint64_t(0);
                } else {
#pragma unroll
                    for (uint32_t bi = 0; bi < 8; ++bi) {
                        const uint32_t key = kvBegin + bi * 8;
                        if (key < kv_len) {
                            const uint32_t validBits = (kv_len - key < 8) ? (kv_len - key) : 8;
                            const uint32_t validMask = (validBits == 8) ? 0xffu : ((1u << validBits) - 1u);
                            hasVisible |= (mask[row * maskRowBytes + key / 8] & validMask) != validMask;
                        }
                    }
                }
            }
            slm_block_store<uint32_t, 1>(slmOffsetState + lid * sizeof(uint32_t), simd<uint32_t, 1>(hasVisible ? 1u : 0u));
            barrier();
            const simd<uint32_t, LOCAL_THREAD> visible = slm_block_load<uint32_t, LOCAL_THREAD>(slmOffsetState);
            if (hmax<uint32_t, uint32_t, LOCAL_THREAD>(visible) == 0) {
                barrier();
                continue;
            }
        }

        // ---------------- QK hidden[0:256] ----------------
        GQA512_32_STAGE_K_HALF(0);
        barrier();

        if (depthHalf == 0) {
            simd<float, 128> qk = 0.0f;
            if (kvBegin + keyGroup * 16 < kv_len && (!GroupedDecode || qGroup == 0)) {
                simd<float, QUERY_FRAG> partial = 0.0f;
                GQA512_32_DPAS_QK(partial);
                qk.template select<QUERY_FRAG, 1>(0) = partial;
            }
            slm_block_store<float, 128>(slmOffsetQK + (qGroup * 4 + keyGroup) * 128 * sizeof(float), qk);
        }
        // Protect K-half0 reads before the same 32KiB region is overwritten.
        barrier();

        // ---------------- QK hidden[256:512] ----------------
        GQA512_32_STAGE_K_HALF(256);
        barrier();

        if (depthHalf == 1) {
            simd<float, 128> qk = slm_block_load<float, 128>(slmOffsetQK + (qGroup * 4 + keyGroup) * 128 * sizeof(float));
            if (kvBegin + keyGroup * 16 < kv_len && (!GroupedDecode || qGroup == 0)) {
                simd<float, QUERY_FRAG> partial = qk.template select<QUERY_FRAG, 1>(0);
                GQA512_32_DPAS_QK(partial);
                qk.template select<QUERY_FRAG, 1>(0) = partial;
            }
            slm_block_store<float, 128>(slmOffsetQK + (qGroup * 4 + keyGroup) * 128 * sizeof(float), qk);
        }
        barrier();

        // ---------------- row softmax: one row per WI ----------------
        const uint32_t  row       = queryTileBegin + lid;
        const bool      activeRow = row < query_rows;
        const uint32_t maskRow   = GroupedDecode ? 0 : row;
        simd<float, 64> qkRow = 0.0f;
        float compensate = 1.0f;
        if (!GroupedDecode || QueryGroupRows != 2 || activeRow) {
            qkRow.select<16, 1>(0)  = slm_block_load<float, 16>(slmOffsetQK + ((qGroup * 4 + 0) * 128 + rowInGroup * 16) * sizeof(float));
            qkRow.select<16, 1>(16) = slm_block_load<float, 16>(slmOffsetQK + ((qGroup * 4 + 1) * 128 + rowInGroup * 16) * sizeof(float));
            qkRow.select<16, 1>(32) = slm_block_load<float, 16>(slmOffsetQK + ((qGroup * 4 + 2) * 128 + rowInGroup * 16) * sizeof(float));
            qkRow.select<16, 1>(48) = slm_block_load<float, 16>(slmOffsetQK + ((qGroup * 4 + 3) * 128 + rowInGroup * 16) * sizeof(float));
            qkRow *= attnScaleLog2E;

            simd<uint16_t, 64>       invalid  = 0;
            const simd<uint32_t, 64> keyIndex = inc64 + kvBegin;
            if (activeRow) {
                if (mask != nullptr && mask_info.type == GGML_TYPE_I8) {
                    simd<uint8_t, 8> maskBytes = 0;
                    const uint32_t   maskByte  = kvBegin >> 3;
                    if ((maskRowBytes & 7u) == 0) {
                        maskBytes = block_load<uint8_t, 8>(mask + maskRow * maskRowBytes + maskByte);
                    } else {
#pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) {
                            if (maskByte + i < maskRowBytes) {
                                maskBytes[i] = mask[maskRow * maskRowBytes + maskByte + i];
                            }
                        }
                    }
                    invalid.select<8, 1>(0)  = (uint8_t) maskBytes[0] & shifter;
                    invalid.select<8, 1>(8)  = (uint8_t) maskBytes[1] & shifter;
                    invalid.select<8, 1>(16) = (uint8_t) maskBytes[2] & shifter;
                    invalid.select<8, 1>(24) = (uint8_t) maskBytes[3] & shifter;
                    invalid.select<8, 1>(32) = (uint8_t) maskBytes[4] & shifter;
                    invalid.select<8, 1>(40) = (uint8_t) maskBytes[5] & shifter;
                    invalid.select<8, 1>(48) = (uint8_t) maskBytes[6] & shifter;
                    invalid.select<8, 1>(56) = (uint8_t) maskBytes[7] & shifter;
                }
                invalid.merge(1, keyIndex >= kv_len);
            } else {
                invalid = 1;
            }

            if (mask != nullptr && mask_info.type != GGML_TYPE_I8) {
                invalid |= ptl_mask::apply<64>(qkRow, mask, mask_info, maskRow, kvBegin, kv_len, token_len, sycl::ext::intel::esimd::detail::log2e);
            }
            qkRow.merge(FP32_MIN, invalid);
            float currentMax = hmax<float, float, 64>(qkRow);
            if (haveState) {
                currentMax = currentMax > prevMax ? currentMax : prevMax;
            }
            qkRow = __ESIMD_NS::exp2<float, 64, float>(qkRow - currentMax);
            qkRow.merge(0.0f, invalid);

            if (haveState) {
                simd<float, 1> compArg(prevMax - currentMax);
                compensate = __ESIMD_NS::exp2<float, 1, float>(compArg)[0];
            }
            runningSum = runningSum * compensate + sycl::ext::intel::esimd::detail::sum<float, float, 64>(qkRow);
            prevMax    = currentMax;
            haveState  = true;
        }

        // State is organized by physical query row, so each qGroup can load 8
        // compensation values contiguously for its 8-row SV tile.
        slm_block_store<float, 1>(slmOffsetState + lid * sizeof(float), simd<float, 1>(compensate));

        simd<fp16, 64> scoreFp16 = qkRow;
#pragma unroll
        for (uint32_t kg = 0; kg < 4; ++kg) {
            slm_block_store<fp16, 16>(slmOffsetS + ((qGroup * 4 + kg) * 128 + rowInGroup * 16) * sizeof(fp16), scoreFp16.select<16, 1>(kg * 16));
        }

        // ---------------- SV hidden[0:256] ----------------
        GQA512_32_STAGE_V_HALF(0);
        barrier();
        if (!GroupedDecode || qGroup == 0) {
            GQA512_32_SV_HALF(outAcc0, outAcc1, true);
        }
        // Protect V-half0 reads before overwrite.
        barrier();

        if constexpr (GroupedDecode) {
            // Add the FP16 score residual without rescaling the output twice.
            simd<fp16, 64> residual = qkRow - simd<float, 64>(scoreFp16);
#pragma unroll
            for (uint32_t kg = 0; kg < 4; ++kg) {
                slm_block_store<fp16, 16>(slmOffsetS + ((qGroup * 4 + kg) * 128 + rowInGroup * 16) * sizeof(fp16), residual.select<16, 1>(kg * 16));
            }
            barrier();
            if (qGroup == 0) {
                GQA512_32_SV_HALF(outAcc0, outAcc1, false);
            }
            barrier();
#pragma unroll
            for (uint32_t kg = 0; kg < 4; ++kg) {
                slm_block_store<fp16, 16>(slmOffsetS + ((qGroup * 4 + kg) * 128 + rowInGroup * 16) * sizeof(fp16), scoreFp16.select<16, 1>(kg * 16));
            }
        }

        // ---------------- SV hidden[256:512] ----------------
        GQA512_32_STAGE_V_HALF(256);
        barrier();
        if (!GroupedDecode || qGroup == 0) {
            GQA512_32_SV_HALF(outAcc2, outAcc3, true);
        }
        // Protect V/S/state reads from next tile's K/visibility stores.
        barrier();
        if constexpr (GroupedDecode) {
            simd<fp16, 64> residual = qkRow - simd<float, 64>(scoreFp16);
#pragma unroll
            for (uint32_t kg = 0; kg < 4; ++kg) {
                slm_block_store<fp16, 16>(slmOffsetS + ((qGroup * 4 + kg) * 128 + rowInGroup * 16) * sizeof(fp16), residual.select<16, 1>(kg * 16));
            }
            barrier();
            if (qGroup == 0) {
                GQA512_32_SV_HALF(outAcc2, outAcc3, false);
            }
            barrier();
        }
    }

#undef GQA512_32_STAGE_K_HALF
#undef GQA512_32_DPAS_QK
#undef GQA512_32_STAGE_V_HALF
#undef GQA512_32_SV_HALF

    // Publish final row sums once; same state area is reused after the KV loop.
    slm_block_store<float, 1>(slmOffsetState + lid * sizeof(float), simd<float, 1>(runningSum));
    if constexpr (GroupedDecode) {
        slm_block_store<float, 1>(slmOffsetState + (32 + lid) * sizeof(float), simd<float, 1>(prevMax));
    }
    barrier();

    simd<float, 8> finalSums = slm_block_load<float, 8>(slmOffsetState + qGroup * 8 * sizeof(float));
    const uint32_t outBase   = (queryTileBegin * q_head + qh) * HIDDEN;
    const uint32_t col0      = slot * 32;
    const uint32_t col1      = HALF + slot * 32;

#pragma unroll
    for (uint32_t r = 0; r < QueryGroupRows; ++r) {
        const uint32_t outRow = queryTileBegin + qGroup * 8 + r;
        if (outRow < query_rows) {
            simd<float, 32> lo;
            lo.select<16, 1>(0)  = outAcc0.template select<16, 1>(r * 16);
            lo.select<16, 1>(16) = outAcc1.template select<16, 1>(r * 16);
            simd<float, 32> hi;
            hi.select<16, 1>(0)  = outAcc2.template select<16, 1>(r * 16);
            hi.select<16, 1>(16) = outAcc3.template select<16, 1>(r * 16);
            if constexpr (GroupedDecode) {
                const uint32_t head = qh * query_rows + outRow;
                float * partial = partials + (size_t(head) * split_count + split_index) * (HIDDEN + 4);
                block_store<float, 32>(partial + col0, lo);
                block_store<float, 32>(partial + col1, hi);
                if (slot == 0) {
                    const auto maxima = slm_block_load<float, 8>(slmOffsetState + 32 * sizeof(float));
                    partial[HIDDEN]     = maxima[r];
                    partial[HIDDEN + 1] = finalSums[r];
                }
                continue;
            }
            if (finalSums[r] != 0.0f) {
                const float invSum = 1.0f / static_cast<float>(finalSums[r]);
                lo *= invSum;
                hi *= invSum;
            } else {
                lo = 0.0f;
                hi = 0.0f;
            }
            block_store<float, 32>(reinterpret_cast<float *>(outputs) + outBase + (qGroup * 8 + r) * q_head * HIDDEN + col0, lo);
            block_store<float, 32>(reinterpret_cast<float *>(outputs) + outBase + (qGroup * 8 + r) * q_head * HIDDEN + col1, hi);
        }
    }
}

template <bool GroupedDecode = false, uint32_t QueryGroupRows = 8, bool Block2DKV = false>
struct gqa_hidden512_xmx16_kernel {
    uint8_t * query;
    uint8_t * kCache;
    uint8_t * vCache;
    uint8_t * mask;
    uint8_t * outputs;
    uint32_t  token_len;
    uint32_t  kv_len;
    uint32_t  kv_head;
    uint32_t  q_head;
    float     attn_scale;
    ptl_gqa_mask mask_info;
    float * partials = nullptr;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        constexpr int grf = QueryGroupRows == 2 ? 128 : 256;
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<grf>,
        };
    }

    void operator()(nd_item<2> ndi) const SYCL_ESIMD_KERNEL { gqa_mat_kernel_hidden512_masked_xmx_simd16_opt<GroupedDecode, QueryGroupRows, Block2DKV>(query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale, ndi, mask_info, partials); }
};

bool runGQA_mat_hidden512_masked_xmx_simd16(sycl::queue * q, uint8_t * query, uint8_t * kCache, uint8_t * vCache, uint8_t * mask, uint8_t * outputs, uint32_t token_len, uint32_t kv_len, uint32_t kv_head, uint32_t q_head, float attn_scale, ptl_gqa_mask mask_info) {
    try {
        constexpr uint32_t QUERY_TILE   = 32;
        constexpr uint32_t LOCAL_THREAD = 32;
        if (token_len == 0 || kv_len == 0 || kv_head == 0 || q_head == 0) {
            return true;
        }
        const uint32_t          queryTileCount = (token_len + QUERY_TILE - 1) / QUERY_TILE;
        const sycl::nd_range<2> range(sycl::range<2>(LOCAL_THREAD * q_head, queryTileCount), sycl::range<2>(LOCAL_THREAD, 1));
        q->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(range, gqa_hidden512_xmx16_kernel<false>{
                                        query,
                                        kCache,
                                        vCache,
                                        mask,
                                        outputs,
                                        token_len,
                                        kv_len,
                                        kv_head,
                                        q_head,
                                        attn_scale,
                                        mask_info,
                                    });
        });
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }
    return true;
}

template <uint32_t LocalThread, uint32_t Step>
ESIMD_INLINE void gqa_kernel_hidden128_masked(uint8_t * qState, uint8_t * kState, uint8_t * vState, uint8_t * mask, uint8_t * out, int kv_len, uint32_t KVHead, uint32_t QHead, float attn_scale, nd_item<2> & ndi) {
    __ESIMD_NS::slm_init(LocalThread * 128 * sizeof(float) + LocalThread * sizeof(float) + LocalThread * sizeof(float));
    constexpr uint32_t slmOffset_qkvResult  = 0;
    constexpr uint32_t slmOffset_softmaxSum = LocalThread * 128 * sizeof(float);
    constexpr uint32_t slmOffset_maxqk      = LocalThread * 128 * sizeof(float) + LocalThread * sizeof(float);

    // attn_scale passed as parameter

    simd<float, 128>       qData;
    simd<float, 128>       accResult = 0.0;
    simd<fp16, Step * 128> kData;
    simd<fp16, Step * 128> vData;
    float                  maxQK      = FP32_MIN;
    float                  accSoftMax = 0.0;

    int loopStep = LocalThread * Step;
    int loopNum  = (kv_len + loopStep - 1) / loopStep;

    int h             = ndi.get_group(0);
    int t             = ndi.get_group(1);
    int token_len     = ndi.get_group_range(1);
    int localLinearId = ndi.get_local_linear_id();

    uint32_t offsetQ      = h * 128 + t * QHead * 128;
    uint32_t offsetK      = h * KVHead / QHead * 128;
    uint32_t offsetV      = h * KVHead / QHead * 128;
    uint32_t offsetOutput = h * 128 + t * QHead * 128;

    // Load Q data
    qData.select<64, 1>(0)  = __ESIMD_ENS::lsc_block_load<float, 64, __ESIMD_ENS::lsc_data_size::default_size, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>((float *) qState + offsetQ);
    qData.select<64, 1>(64) = __ESIMD_ENS::lsc_block_load<float, 64, __ESIMD_ENS::lsc_data_size::default_size, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>((float *) qState + offsetQ + 64);

    for (int l = 0; l < loopNum; l++) {
        uint32_t mask_byte_offset = t * ((kv_len + 7) / 8) + (l * loopStep + localLinearId * Step) / 8;
        uint32_t mask_bit_offset  = (l * loopStep + localLinearId * Step) % 8;
        uint8_t  mask_int         = mask[mask_byte_offset];

        if (l * loopStep + localLinearId * Step >= kv_len) {
            break;
        }
#pragma unroll
        for (int s = 0; s < Step; s++) {
            //if (l * loopStep + localLinearId * Step + s < kv_len - token_len + t + 1)
            if ((mask_int & (1 << (s + mask_bit_offset))) == 0) {
                kData.template select<128, 1>(s * 128) = __ESIMD_ENS::lsc_block_load<fp16, 128, __ESIMD_ENS::lsc_data_size::default_size, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(
                    (fp16 *) kState + offsetK + (l * loopStep + localLinearId * Step + s) * KVHead * 128);
            }
        }
#pragma unroll
        for (int s = 0; s < Step; s++) {
            //if (l * loopStep + localLinearId * Step + s < kv_len - token_len + t + 1)
            if ((mask_int & (1 << (s + mask_bit_offset))) == 0) {
                vData.template select<128, 1>(s * 128) = __ESIMD_ENS::lsc_block_load<fp16, 128, __ESIMD_ENS::lsc_data_size::default_size, __ESIMD_ENS::cache_hint::cached, __ESIMD_ENS::cache_hint::cached>(
                    (fp16 *) vState + offsetV + (l * loopStep + localLinearId * Step + s) * KVHead * 128);
            }
        }

#pragma unroll
        for (int s = 0; s < Step; s++) {
            // if (mask_int & (1 << (s + mask_bit_offset)))
            // {
            //     continue;
            // }
            // if (l * loopStep + localLinearId * Step + s >= kv_len - token_len + t + 1)
            if (mask_int & (1 << (s + mask_bit_offset))) {
                continue;
            }
            simd<float, 128> temp     = qData.select<128, 1>(0) * kData.template select<128, 1>(s * 128);
            float            qkResult = sycl::ext::intel::esimd::detail::sum<float, float, 128>(temp) * attn_scale;
            if (qkResult > maxQK) {
                float compensate = sycl::ext::intel::esimd::exp(maxQK - qkResult);
                accResult        = accResult * compensate + vData.template select<128, 1>(s * 128);
                accSoftMax       = accSoftMax * compensate + 1.0;
                maxQK            = qkResult;
            } else {
                float compensate = sycl::ext::intel::esimd::exp(qkResult - maxQK);
                accResult        = accResult + compensate * vData.template select<128, 1>(s * 128);
                accSoftMax       = accSoftMax + compensate;
            }
        }
    }

    slm_block_store<float, 1>(slmOffset_maxqk + localLinearId * sizeof(float), maxQK);

    barrier();

    simd<float, LocalThread> maxQKs      = slm_block_load<float, LocalThread>(slmOffset_maxqk);
    float                    globalMaxQK = hmax<float, float, LocalThread>(maxQKs);
    float                    compensate  = sycl::ext::intel::esimd::exp(maxQK - globalMaxQK);
    accResult                            = accResult * compensate;
    accSoftMax                           = accSoftMax * compensate;
    slm_block_store<float, 128>(slmOffset_qkvResult + localLinearId * 128 * sizeof(float), accResult.select<128, 1>(0));
    slm_block_store<float, 1>(slmOffset_softmaxSum + localLinearId * sizeof(float), accSoftMax);

    barrier();

    constexpr uint32_t accBlock = LocalThread / 4;
    if (localLinearId < 4) {
        accResult  = 0.0;
        accSoftMax = 0.0;
#pragma unroll
        for (int i = 0; i < accBlock; i++) {
            accResult  = accResult + slm_block_load<float, 128>(slmOffset_qkvResult + (localLinearId * accBlock + i) * 128 * sizeof(float));
            accSoftMax = accSoftMax + slm_block_load<float, 1>(slmOffset_softmaxSum + (localLinearId * accBlock + i) * sizeof(float));
        }

        slm_block_store<float, 128>(slmOffset_qkvResult + localLinearId * accBlock * 128 * sizeof(float), accResult.select<128, 1>(0));
        slm_block_store<float, 1>(slmOffset_softmaxSum + localLinearId * accBlock * sizeof(float), accSoftMax);
    }

    barrier();

    if (localLinearId == 0) {
        accResult  = 0.0;
        accSoftMax = 0.0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            accResult  = accResult + slm_block_load<float, 128>(slmOffset_qkvResult + i * accBlock * 128 * sizeof(float));
            accSoftMax = accSoftMax + slm_block_load<float, 1>(slmOffset_softmaxSum + i * accBlock * sizeof(float));
        }

        if (accSoftMax > 0) {
            accResult = accResult / accSoftMax;
        } else {
            accResult = 0;
        }

        block_store<float, 128>((float *) out + offsetOutput, accResult.select<128, 1>(0));
    }
}

bool runGQA_vec_masked_hidden128(sycl::queue * q, uint8_t * query, uint8_t * kCache, uint8_t * vCache, uint8_t * mask, uint8_t * outputs, uint32_t token_len, uint32_t kv_len, uint32_t kv_head, uint32_t q_head, float attn_scale) {
    sycl::event e;
    try {
        const uint32_t    localThread = 32;
        sycl::range<2>    GlobalRange(localThread * q_head, token_len);
        sycl::range<2>    LocalRange(localThread, 1);
        sycl::nd_range<2> Range(GlobalRange, LocalRange);

        e = q->submit([&](handler & cgh) { cgh.parallel_for(Range, [=](nd_item<2> ndi) SYCL_ESIMD_KERNEL { gqa_kernel_hidden128_masked<localThread, 4>(query, kCache, vCache, mask, outputs, kv_len, kv_head, q_head, attn_scale, ndi); }); });
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }

    return true;
}

template <uint32_t HeadDim, uint32_t LocalThread>
bool runGQA_vec_masked_slim_impl(sycl::queue * q, uint8_t * query, uint8_t * kCache, uint8_t * vCache, uint8_t * mask, uint8_t * outputs, uint32_t token_len, uint32_t kv_len, uint32_t kv_head, uint32_t q_head, float attn_scale, ptl_gqa_mask mask_info) {
    try {
        constexpr uint32_t Step            = 4;
        constexpr uint32_t ReduceThread    = 4;
        constexpr uint32_t ReduceBlock     = LocalThread / ReduceThread;
        constexpr uint32_t SlmPartial      = 0;
        constexpr uint32_t SlmAggregate    = SlmPartial + LocalThread * HeadDim * sizeof(float);
        constexpr uint32_t SlmPartialSum   = SlmAggregate + ReduceThread * HeadDim * sizeof(float);
        constexpr uint32_t SlmMax          = SlmPartialSum + LocalThread * sizeof(float);
        constexpr uint32_t SlmAggregateSum = SlmMax + LocalThread * sizeof(float);
        constexpr uint32_t SlmBytes        = SlmAggregateSum + ReduceThread * sizeof(float);

        const sycl::nd_range<1> range(sycl::range<1>(q_head * token_len * LocalThread), sycl::range<1>(LocalThread));
        q->submit([&](handler & cgh) {
            cgh.parallel_for(range, [=](nd_item<1> ndi) SYCL_ESIMD_KERNEL {
                __ESIMD_NS::slm_init(SlmBytes);

                const uint32_t h           = ndi.get_group(0) % q_head;
                const uint32_t t           = ndi.get_group(0) / q_head;
                const uint32_t lid         = ndi.get_local_linear_id();
                const uint32_t kv_h        = h / (q_head / kv_head);
                const uint32_t q_offset    = (t * q_head + h) * HeadDim;

                simd<fp16, HeadDim> q_data;
#pragma unroll
                for (uint32_t block = 0; block < HeadDim / 128; ++block) {
                    q_data.template select<128, 1>(block * 128) = block_load<float, 128>((float *) query + q_offset + block * 128);
                }

                simd<float, HeadDim> result      = 0.0f;
                float                max_qk      = FP32_MIN;
                float                softmax_sum = 0.0f;
                for (uint32_t base = lid * Step; base < kv_len; base += LocalThread * Step) {
#pragma unroll
                    for (uint32_t s = 0; s < Step; ++s) {
                        const uint32_t kv = base + s;
                        if (kv >= kv_len) {
                            continue;
                        }
                        const float bias = ptl_mask::at(mask, mask_info, t, kv, kv_len);
                        if (bias == ptl_mask::negative_infinity) {
                            continue;
                        }

                        const uint32_t cache_offset = (kv * kv_head + kv_h) * HeadDim;
                        float          qk           = 0.0f;
#pragma unroll
                        for (uint32_t block = 0; block < HeadDim / 128; ++block) {
                            const simd<float, 128> q_block = q_data.template select<128, 1>(block * 128);
                            const simd<float, 128> k_block = block_load<fp16, 128>((fp16 *) kCache + cache_offset + block * 128);
                            qk += sycl::ext::intel::esimd::detail::sum<float, float, 128>(q_block * k_block);
                        }
                        qk = qk * attn_scale + bias;

                        const bool  new_max    = qk > max_qk;
                        const float compensate = sycl::ext::intel::esimd::exp(new_max ? max_qk - qk : qk - max_qk);
#pragma unroll
                        for (uint32_t block = 0; block < HeadDim / 128; ++block) {
                            const simd<float, 128> v_block              = block_load<fp16, 128>((fp16 *) vCache + cache_offset + block * 128);
                            const simd<float, 128> old                  = result.template select<128, 1>(block * 128);
                            result.template select<128, 1>(block * 128) = new_max ? old * compensate + v_block : old + compensate * v_block;
                        }
                        softmax_sum = new_max ? softmax_sum * compensate + 1.0f : softmax_sum + compensate;
                        max_qk      = new_max ? qk : max_qk;
                    }
                }

                slm_block_store<float, 1>(SlmMax + lid * sizeof(float), max_qk);
                barrier();
                const simd<float, LocalThread> local_max   = slm_block_load<float, LocalThread>(SlmMax);
                const float                    global_max  = hmax<float, float, LocalThread>(local_max);
                const float                    local_scale = sycl::ext::intel::esimd::exp(max_qk - global_max);
                result *= local_scale;
                softmax_sum *= local_scale;
                slm_block_store<float, HeadDim>(SlmPartial + lid * HeadDim * sizeof(float), result);
                slm_block_store<float, 1>(SlmPartialSum + lid * sizeof(float), softmax_sum);
                barrier();

                if (lid < ReduceThread) {
                    result      = 0.0f;
                    softmax_sum = 0.0f;
#pragma unroll
                    for (uint32_t i = 0; i < ReduceBlock; ++i) {
                        const uint32_t source = lid * ReduceBlock + i;
                        result += slm_block_load<float, HeadDim>(SlmPartial + source * HeadDim * sizeof(float));
                        softmax_sum += slm_block_load<float, 1>(SlmPartialSum + source * sizeof(float))[0];
                    }
                    slm_block_store<float, HeadDim>(SlmAggregate + lid * HeadDim * sizeof(float), result);
                    slm_block_store<float, 1>(SlmAggregateSum + lid * sizeof(float), softmax_sum);
                }
                barrier();

                if (lid == 0) {
                    result      = 0.0f;
                    softmax_sum = 0.0f;
#pragma unroll
                    for (uint32_t i = 0; i < ReduceThread; ++i) {
                        result += slm_block_load<float, HeadDim>(SlmAggregate + i * HeadDim * sizeof(float));
                        softmax_sum += slm_block_load<float, 1>(SlmAggregateSum + i * sizeof(float))[0];
                    }
                    result = softmax_sum > 0.0f ? result / softmax_sum : 0.0f;
#pragma unroll
                    for (uint32_t block = 0; block < HeadDim / 128; ++block) {
                        block_store<float, 128>((float *) outputs + q_offset + block * 128, result.template select<128, 1>(block * 128));
                    }
                }
            });
        });
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }
    return true;
}

bool runGQA_vec_masked(sycl::queue * q, uint8_t * query, uint8_t * kCache, uint8_t * vCache, uint8_t * mask, uint8_t * outputs, uint32_t token_len, uint32_t kv_len, uint32_t kv_head, uint32_t q_head, uint32_t head_dim, float attn_scale, ptl_gqa_mask mask_info) {
    switch (head_dim) {
        case 128:
            if (mask_info.type != GGML_TYPE_I8) {
                return runGQA_vec_masked_slim_impl<128, 32>(q, query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale, mask_info);
            }
            return runGQA_vec_masked_hidden128(q, query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale);
        case 256:
            return runGQA_vec_masked_slim_impl<256, 32>(q, query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale, mask_info);
        case 512:
            return runGQA_vec_masked_slim_impl<512, 32>(q, query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale, mask_info);
        default:
            return false;
    }
}

bool runGQA_mat_masked_xmx(sycl::queue * q,
                           uint8_t *     query,
                           uint8_t *     kCache,
                           uint8_t *     vCache,
                           uint8_t *     mask,
                           uint8_t *     outputs,
                           uint32_t      token_len,
                           uint32_t      kv_len,
                           uint32_t      kv_head,
                           uint32_t      q_head,
                           uint32_t      head_dim,
                           float         attn_scale, ptl_gqa_mask mask_info) {
    switch (head_dim) {
        case 128:
            return runGQA_mat_hidden128_masked_xmx_simd16(q, query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale, mask_info);
        case 256:
            return runGQA_mat_hidden256_masked_xmx_simd16(q, query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale, mask_info);
        case 512:
            return runGQA_mat_hidden512_masked_xmx_simd16(q, query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale, mask_info);
        default:
            return false;
    }

    return false;
}

namespace ptl {

bool supports_gqa(gpu_arch arch, const ggml_tensor * query, const ggml_tensor * key, const ggml_tensor * value, const ggml_tensor * mask, const ggml_tensor * output) {
    if (arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u) {
        return false;
    }
    if ((query->ne[0] != 128 && query->ne[0] != 256 && query->ne[0] != 512) || key->ne[0] != query->ne[0] || value->ne[0] != query->ne[0] || query->ne[3] != 1 || key->ne[3] != 1 || value->ne[3] != 1 || query->ne[2] % key->ne[2] != 0 ||
        query->ne[1] > key->ne[1] || key->type != value->type || (query->type != GGML_TYPE_F32 && query->type != GGML_TYPE_F16) || output->type != query->type ||
        (mask != nullptr && mask->type != GGML_TYPE_I8 && mask->type != GGML_TYPE_F16)) {
        return false;
    }
    if (mask != nullptr && mask->type != GGML_TYPE_I8 &&
        (query->type != GGML_TYPE_F32 || mask->ne[0] < key->ne[1] || mask->ne[1] < query->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
         mask->nb[0] != ggml_type_size(mask->type) || mask->nb[1] < mask->ne[0] * mask->nb[0])) {
        return false;
    }
    if (key->type == GGML_TYPE_Q8_0) {
        return query->ne[0] == 128 || ((query->ne[0] == 256 || query->ne[0] == 512) && query->type == GGML_TYPE_F32 && query->ne[1] > 4);
    }
    if (key->type != GGML_TYPE_F16) {
        return false;
    }
    return true;
}

bool gqa(ggml_backend_sycl_context & ctx, const ggml_tensor * query, const ggml_tensor * key, const ggml_tensor * value, const ggml_tensor * mask, ggml_tensor * output, float scale) {
    sycl::queue * queue = ctx.stream();
    if (queue == nullptr) {
        return false;
    }
    const gpu_arch arch = queue->get_device().get_info<syclex::info::device::architecture>();
    if (!supports_gqa(arch, query, key, value, mask, output)) {
        return false;
    }

    const uint32_t token_len = static_cast<uint32_t>(query->ne[1]);
    const uint32_t kv_len    = static_cast<uint32_t>(key->ne[1]);
    const uint32_t kv_heads  = static_cast<uint32_t>(key->ne[2]);
    const uint32_t q_heads   = static_cast<uint32_t>(query->ne[2]);
    const uint32_t head_dim  = static_cast<uint32_t>(query->ne[0]);
    if (scale == 0.0f) {
        scale = 1.0f / sycl::sqrt(static_cast<float>(query->ne[0]));
    }
    auto * query_data  = static_cast<uint8_t *>(query->data);
    auto * key_data    = static_cast<uint8_t *>(key->data);
    auto * value_data  = static_cast<uint8_t *>(value->data);
    auto * output_data = static_cast<uint8_t *>(output->data);
    auto * mask_data   = mask != nullptr ? static_cast<uint8_t *>(mask->data) : nullptr;
    const ptl_gqa_mask mask_info = mask != nullptr ? ptl_gqa_mask{mask->type, mask->nb[1]} : ptl_gqa_mask{};

    if (query->ne[0] == 512 && query->ne[1] == 1 && query->ne[2] == 16 && (key->ne[2] == 2 || (key->ne[2] == 8 && value->ne[2] == 8 && value->ne[1] == key->ne[1])) && key->ne[1] >= 1024 &&
        key->ne[1] <= UINT32_MAX / (512 * key->ne[2] * sizeof(fp16)) && key->type == GGML_TYPE_F16 && query->type == GGML_TYPE_F32) {
        constexpr uint32_t          local_thread   = 32;
        constexpr uint32_t          partial_stride = 512 + 4;
        const uint32_t              split_count    = std::min((kv_len + 255) / 256, 32u);
        ggml_sycl_pool_alloc<float> partial_buffer(ctx.pool());
        float *                     partials = partial_buffer.alloc(size_t(q_heads) * split_count * partial_stride);
        GGML_SYCL_DEBUG("PTL GQA grouped split-KV: D=512 KV=%u heads/group=%u splits=%u local=%u\n", kv_len, q_heads / kv_heads, split_count, local_thread);
        const sycl::nd_range<2> range(sycl::range<2>(local_thread * kv_heads, split_count), sycl::range<2>(local_thread, 1));
        if (kv_heads == 8) {
            const sycl::nd_range<2> grouped_range(sycl::range<2>(local_thread * split_count, kv_heads), sycl::range<2>(local_thread, 1));
            if (reinterpret_cast<uintptr_t>(key_data) % 64 == 0 && reinterpret_cast<uintptr_t>(value_data) % 64 == 0) {
                queue->submit([&](sycl::handler & cgh) {
                    cgh.parallel_for(grouped_range, gqa_hidden512_xmx16_kernel<true, 2, true>{ query_data, key_data, value_data, mask_data, output_data, token_len, kv_len, kv_heads, q_heads, scale, mask_info, partials });
                });
            } else {
                queue->submit([&](sycl::handler & cgh) {
                    cgh.parallel_for(grouped_range, gqa_hidden512_xmx16_kernel<true, 2>{ query_data, key_data, value_data, mask_data, output_data, token_len, kv_len, kv_heads, q_heads, scale, mask_info, partials });
                });
            }
        } else {
            queue->submit(
                [&](sycl::handler & cgh) { cgh.parallel_for(range, gqa_hidden512_xmx16_kernel<true>{ query_data, key_data, value_data, mask_data, output_data, token_len, kv_len, kv_heads, q_heads, scale, mask_info, partials }); });
        }

        // Merge unnormalized partials after rescaling them to the same maximum.
        queue->parallel_for(sycl::nd_range<1>(sycl::range<1>(q_heads * 128), sycl::range<1>(128)), [=](sycl::nd_item<1> item) {
            const uint32_t head    = item.get_group(0);
            const uint32_t lane    = item.get_local_id(0);
            const float *  data    = partials + size_t(head) * split_count * partial_stride;
            float          maximum = FP32_MIN;
            for (uint32_t s = 0; s < split_count; ++s) {
                maximum = sycl::fmax(maximum, data[s * partial_stride + 512]);
            }
            float               sum = 0.0f;
            sycl::vec<float, 4> result(0.0f);
            for (uint32_t s = 0; s < split_count; ++s) {
                const float weight = sycl::exp2(data[s * partial_stride + 512] - maximum);
                sum += weight * data[s * partial_stride + 513];
                for (uint32_t b = 0; b < 4; ++b) {
                    result[b] += weight * data[s * partial_stride + lane + b * 128];
                }
            }
            for (uint32_t b = 0; b < 4; ++b) {
                reinterpret_cast<float *>(output_data)[head * 512 + lane + b * 128] = sum > 0.0f ? result[b] / sum : 0.0f;
            }
        });
        return true;
    }

    if (key->type == GGML_TYPE_Q8_0) {
        if (token_len > 4) {
            return runGQA_mat_q80_masked_xmx(queue, query_data, key_data, value_data, mask_data, output_data, token_len, kv_len, kv_heads, q_heads, head_dim, scale, mask_info);
        }
        return runGQA_vec_q80_masked(queue, query_data, key_data, value_data, mask_data, output_data, token_len, kv_len, kv_heads, q_heads, head_dim, scale, mask_info);
    }
    const bool use_vec_short = mask_data != nullptr && head_dim == 256 && q_heads == 16 && kv_heads == 2 &&
                               kv_len >= 1024 && kv_len <= 4104 &&
                               (mask_info.type == GGML_TYPE_I8 ?
                                    token_len <= 8 && (((kv_len + 7) / 8) & 7u) != 0 : token_len <= 7);
    if (token_len > 4 && !use_vec_short) {
        return runGQA_mat_masked_xmx(queue, query_data, key_data, value_data, mask_data, output_data, token_len, kv_len, kv_heads, q_heads, head_dim, scale, mask_info);
    }
    return runGQA_vec_masked(queue, query_data, key_data, value_data, mask_data, output_data, token_len, kv_len, kv_heads, q_heads, head_dim, scale, mask_info);
}

}  // namespace ptl
