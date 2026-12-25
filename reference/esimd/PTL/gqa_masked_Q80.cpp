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
#include <stdint.h>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

typedef sycl::half fp16;
using namespace std;
using namespace sycl;
using namespace sycl::ext::intel::esimd;

#define FP32_MIN (-3.4e+38F)

// MT: mask element type (float for fp32 mask, fp16 for fp16 mask)
template <typename IT, typename OT>
bool runGQA_mat_q80_hidden128_masked_xmx_simd16(sycl::queue * q,
                                                uint8_t *     query,
                                                uint8_t *     kcache_data,
                                                uint8_t *     vcache_data,
                                                uint8_t *     mask_data,
                                                uint8_t *     outputs,
                                                uint32_t      token_len,
                                                uint32_t      kv_len,
                                                uint32_t      kv_head,
                                                uint32_t      q_head,
                                                float         attn_scale, ptl_gqa_mask mask_info) {
    const uint32_t    localThread = 32;
    uint32_t          vThreadnum  = (token_len + 63) / 64;
    sycl::range<2>    GlobalRange(localThread * q_head, vThreadnum);
    sycl::range<2>    LocalRange(localThread, 1);
    sycl::nd_range<2> Range(GlobalRange, LocalRange);
    // sycl::queue *     q = (sycl::queue *) stream;

    uint32_t cacheline_size = kv_head * 128 / 32 * 34;

    q->submit([&](handler & cgh) {
        cgh.parallel_for(Range, [=](nd_item<2> ndi) SYCL_ESIMD_KERNEL {
            __ESIMD_NS::slm_init(64 * 128 * sizeof(fp16) + 64 * 128 * sizeof(fp16) + 64 * 128 * sizeof(fp16) + 64 * 64 * sizeof(fp16) + 64 * sizeof(float) + 64 * sizeof(float));
            constexpr uint32_t slmOffset_shuffled_QData  = 0;
            constexpr uint32_t slmOffset_shuffled_KData  = 64 * 128 * sizeof(fp16);
            constexpr uint32_t slmOffset_shuffled_QKData = slmOffset_shuffled_QData;
            constexpr uint32_t slmOffset_shuffled_SData  = 64 * 128 * sizeof(fp16) + 64 * 128 * sizeof(fp16) + 64 * 128 * sizeof(fp16);

            constexpr uint32_t slmOffset_shuffled_VData = 64 * 128 * sizeof(fp16) + 64 * 128 * sizeof(fp16);
            constexpr uint32_t slmOffset_accSoftMax     = 64 * 128 * sizeof(fp16) + 64 * 128 * sizeof(fp16) + 64 * 128 * sizeof(fp16) + 64 * 64 * sizeof(fp16);
            constexpr uint32_t slmOffset_compensates    = 64 * 128 * sizeof(fp16) + 64 * 128 * sizeof(fp16) + 64 * 128 * sizeof(fp16) + 64 * 64 * sizeof(fp16) + 64 * sizeof(float);

            simd<uint32_t, 32> mask_mask({ 0x00000001, 0x00000002, 0x00000004, 0x00000008, 0x00000010, 0x00000020, 0x00000040, 0x00000080, 0x00000100, 0x00000200, 0x00000400, 0x00000800, 0x00001000, 0x00002000, 0x00004000, 0x00008000,
                                           0x00010000, 0x00020000, 0x00040000, 0x00080000, 0x00100000, 0x00200000, 0x00400000, 0x00800000, 0x01000000, 0x02000000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000, 0x80000000 });

            int h             = ndi.get_group(0);
            int v             = ndi.get_group(1);
            int localLinearId = ndi.get_local_linear_id();

            uint32_t offsetQ = v * 64 * q_head * 128 + h * 128;
            int      hk      = h * kv_head / q_head;

            int             hh        = localLinearId & 0x07;
            int             vv        = localLinearId >> 3;
            simd<fp16, 128> qDataBuf0 = 0.0;
            simd<fp16, 128> qDataBuf1 = 0.0;

            if (v * 64 + localLinearId < token_len) {
                qDataBuf0 = block_load<IT, 128>((IT *) query + offsetQ + localLinearId * q_head * 128);
            }
            if (v * 64 + localLinearId + 32 < token_len) {
                qDataBuf1 = block_load<IT, 128>((IT *) query + offsetQ + (32 + localLinearId) * q_head * 128);
            }

            int bidx = localLinearId >> 3;
            int iidx = localLinearId & 0x7;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                slm_block_store<fp16, 16>(slmOffset_shuffled_QData + sizeof(fp16) * (iidx * 16 + i * 8 * 16 + bidx * 8 * 16 * 8), qDataBuf0.select<16, 1>(i * 16));
                slm_block_store<fp16, 16>(slmOffset_shuffled_QData + sizeof(fp16) * (iidx * 16 + i * 8 * 16 + 32 * 128 + bidx * 8 * 16 * 8), qDataBuf1.select<16, 1>(i * 16));
            }

            barrier();
            simd<uint32_t, 16> base16Offset({ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 });
            simd<uint32_t, 64> base64Offset;
            base64Offset.select<16, 1>(0)  = base16Offset;
            base64Offset.select<16, 1>(16) = base64Offset.select<16, 1>(0) + 16;
            base64Offset.select<16, 1>(32) = base64Offset.select<16, 1>(16) + 16;
            base64Offset.select<16, 1>(48) = base64Offset.select<16, 1>(32) + 16;

            simd<fp16, 128> qData0 = slm_block_load<fp16, 128>(slmOffset_shuffled_QData + hh * 8 * 128 * sizeof(fp16) + 0 * 8 * 16 * sizeof(fp16));
            simd<fp16, 128> qData1 = slm_block_load<fp16, 128>(slmOffset_shuffled_QData + hh * 8 * 128 * sizeof(fp16) + 1 * 8 * 16 * sizeof(fp16));
            simd<fp16, 128> qData2 = slm_block_load<fp16, 128>(slmOffset_shuffled_QData + hh * 8 * 128 * sizeof(fp16) + 2 * 8 * 16 * sizeof(fp16));
            simd<fp16, 128> qData3 = slm_block_load<fp16, 128>(slmOffset_shuffled_QData + hh * 8 * 128 * sizeof(fp16) + 3 * 8 * 16 * sizeof(fp16));
            simd<fp16, 128> qData4 = slm_block_load<fp16, 128>(slmOffset_shuffled_QData + hh * 8 * 128 * sizeof(fp16) + 4 * 8 * 16 * sizeof(fp16));
            simd<fp16, 128> qData5 = slm_block_load<fp16, 128>(slmOffset_shuffled_QData + hh * 8 * 128 * sizeof(fp16) + 5 * 8 * 16 * sizeof(fp16));
            simd<fp16, 128> qData6 = slm_block_load<fp16, 128>(slmOffset_shuffled_QData + hh * 8 * 128 * sizeof(fp16) + 6 * 8 * 16 * sizeof(fp16));
            simd<fp16, 128> qData7 = slm_block_load<fp16, 128>(slmOffset_shuffled_QData + hh * 8 * 128 * sizeof(fp16) + 7 * 8 * 16 * sizeof(fp16));

            simd<fp16, 256> kData0;
            simd<fp16, 256> kData1;
            simd<fp16, 256> kData2;
            simd<fp16, 256> kData3;
            simd<fp16, 256> kData4;
            simd<fp16, 256> kData5;
            simd<fp16, 256> kData6;
            simd<fp16, 256> kData7;

            simd<fp16, 256> vData0;
            simd<fp16, 256> vData1;
            simd<fp16, 256> vData2;
            simd<fp16, 256> vData3;
            simd<fp16, 256> vData4;
            simd<fp16, 256> vData5;
            simd<fp16, 256> vData6;
            simd<fp16, 256> vData7;

            simd<fp16, 128> sData0;
            simd<fp16, 128> sData1;
            simd<fp16, 128> sData2;
            simd<fp16, 128> sData3;

            int loopStep = 8 * 8;
            int loopNum  = (kv_len + loopStep - 1) / loopStep;

            int                kbidx            = localLinearId >> 3;
            int                kiidx            = localLinearId & 0x07;
            simd<uint32_t, 16> scatteredOffsetK = kbidx * 16 * cacheline_size + base16Offset * cacheline_size + hk * 128 + kiidx * 16;
            uint32_t           directOffsetV    = localLinearId * cacheline_size * 2 + hk * 128;

            simd<uint32_t, 16> scatteredOffsetKScale = kbidx * 16 * cacheline_size + base16Offset * cacheline_size + kv_head * 128 + (hk * 4 + kiidx / 2) * sizeof(fp16);
            simd<uint32_t, 4>  temp({ 0, 2, 4, 6 });
            simd<uint32_t, 8>  scatteredOffsetVScale;
            scatteredOffsetVScale.select<4, 1>(0) = localLinearId * cacheline_size * 2 + kv_head * 128 + hk * 4 * sizeof(fp16) + temp;
            scatteredOffsetVScale.select<4, 1>(4) = scatteredOffsetVScale.select<4, 1>(0) + cacheline_size;

            simd<float, 8 * 32> accResult = 0.0;
            float               prevmax0  = FP32_MIN;
            float               prevmax1  = FP32_MIN;

            simd<uint32_t, 16> kReadIdx = kbidx * 16 + base16Offset;
            simd<uint32_t, 8>  vReadIdx({ 0, 0, 0, 0, 1, 1, 1, 1 });
            vReadIdx += localLinearId * 2;

            for (int l = 0; l < loopNum; l++) {
                simd<int8_t, 256> kRaw         = 0;
                kRaw.bit_cast_view<uint32_t>() = gather<uint32_t, 64, 4>((uint32_t *) kcache_data, scatteredOffsetK, kReadIdx < kv_len);
                simd<fp16, 16> kScale          = 0.0;
                kScale                         = gather<fp16, 16, 1>((fp16 *) kcache_data, scatteredOffsetKScale, kReadIdx < kv_len);
                kScale.merge(0.0f, kReadIdx >= kv_len);

                scatteredOffsetK += loopStep * cacheline_size;
                scatteredOffsetKScale += loopStep * cacheline_size;
                kReadIdx += loopStep;

                simd<int8_t, 128> vRaw0 = 0.0;
                simd<int8_t, 128> vRaw1 = 0.0;

                if (l * loopStep + 2 * localLinearId < kv_len) {
                    vRaw0 = block_load<int8_t, 128>((int8_t *) vcache_data + directOffsetV);
                }
                if (l * loopStep + 2 * localLinearId + 1 < kv_len) {
                    vRaw1 = block_load<int8_t, 128>((int8_t *) vcache_data + directOffsetV + cacheline_size);
                }
                simd<fp16, 8> vScale = 0.0;
                vScale               = gather<fp16, 8>((fp16 *) vcache_data, scatteredOffsetVScale, vReadIdx < kv_len);
                vScale.merge(0.0f, vReadIdx >= kv_len);

                directOffsetV += loopStep * cacheline_size;
                scatteredOffsetVScale += loopStep * cacheline_size;
                vReadIdx += loopStep;

                simd<fp16, 256> kDataTemp;
                simd<fp16, 32>  kScaleTemp;
                kScaleTemp.select<16, 2>(0) = kScale;
                kScaleTemp.select<16, 2>(1) = kScale;

#pragma unroll
                for (int k = 0; k < 4; k++) {
                    simd<int8_t, 32> kRawTemp;
                    kRawTemp.bit_cast_view<uint16_t>()   = kRaw.bit_cast_view<uint16_t>().select<16, 2>(k * 32);
                    kDataTemp.select<32, 1>(k * 64)      = kScaleTemp * kRawTemp;
                    kRawTemp.bit_cast_view<uint16_t>()   = kRaw.bit_cast_view<uint16_t>().select<16, 2>(k * 32 + 1);
                    kDataTemp.select<32, 1>(k * 64 + 32) = kScaleTemp * kRawTemp;
                }

                slm_block_store<fp16, 256>(slmOffset_shuffled_KData + localLinearId * 256 * sizeof(fp16), kDataTemp);

                barrier();

                simd<fp16, 128> vDataTemp0;
                simd<fp16, 128> vDataTemp1;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    vDataTemp0.select<32, 1>(i * 32) = vScale[i] * vRaw0.select<32, 1>(i * 32);
                    vDataTemp1.select<32, 1>(i * 32) = vScale[4 + i] * vRaw1.select<32, 1>(i * 32);
                }

#pragma unroll
                for (int i = 0; i < 8; i++) {
                    simd<fp16, 32> temp;
                    temp.select<16, 2>(0) = vDataTemp0.select<16, 1>(i * 16);
                    temp.select<16, 2>(1) = vDataTemp1.select<16, 1>(i * 16);
                    slm_block_store<fp16, 32>(slmOffset_shuffled_VData + sizeof(fp16) * (localLinearId * 2 * 16 + i * 16 * 64), temp);
                }

                simd<float, 128> acc = 0.0;

                // No needCompute skip for arbitrary mask — always compute
                {
                    kData0 = slm_block_load<fp16, 256>(slmOffset_shuffled_KData + (vv * 16 * 128 + 0 * 16 * 16) * sizeof(fp16));
                    acc    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, kData0, qData0);
                    kData1 = slm_block_load<fp16, 256>(slmOffset_shuffled_KData + (vv * 16 * 128 + 1 * 16 * 16) * sizeof(fp16));
                    acc    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, kData1, qData1);
                    kData2 = slm_block_load<fp16, 256>(slmOffset_shuffled_KData + (vv * 16 * 128 + 2 * 16 * 16) * sizeof(fp16));
                    acc    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, kData2, qData2);
                    kData3 = slm_block_load<fp16, 256>(slmOffset_shuffled_KData + (vv * 16 * 128 + 3 * 16 * 16) * sizeof(fp16));
                    acc    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, kData3, qData3);
                    kData4 = slm_block_load<fp16, 256>(slmOffset_shuffled_KData + (vv * 16 * 128 + 4 * 16 * 16) * sizeof(fp16));
                    acc    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, kData4, qData4);
                    kData5 = slm_block_load<fp16, 256>(slmOffset_shuffled_KData + (vv * 16 * 128 + 5 * 16 * 16) * sizeof(fp16));
                    acc    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, kData5, qData5);
                    kData6 = slm_block_load<fp16, 256>(slmOffset_shuffled_KData + (vv * 16 * 128 + 6 * 16 * 16) * sizeof(fp16));
                    acc    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, kData6, qData6);
                    kData7 = slm_block_load<fp16, 256>(slmOffset_shuffled_KData + (vv * 16 * 128 + 7 * 16 * 16) * sizeof(fp16));
                    acc    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, kData7, qData7);
                }
                slm_block_store<float, 128>(slmOffset_shuffled_QKData + sizeof(float) * (localLinearId * 128), acc);

                barrier();
                simd<float, 64> qkrow0;
                simd<float, 64> qkrow1;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    qkrow0.select<16, 1>(i * 16) = slm_block_load<float, 16>(slmOffset_shuffled_QKData + sizeof(float) * (i * 16 * 64 + 16 * 2 * localLinearId));
                    qkrow1.select<16, 1>(i * 16) = slm_block_load<float, 16>(slmOffset_shuffled_QKData + sizeof(float) * (i * 16 * 64 + 16 * 2 * localLinearId + 16));
                }

                qkrow0 = qkrow0 * attn_scale;
                qkrow1 = qkrow1 * attn_scale;

                // Load arbitrary mask values and add to QK
                uint32_t q_row0  = v * 64 + localLinearId * 2;
                uint32_t q_row1  = q_row0 + 1;
                uint32_t k_start = l * loopStep;

                simd<float, 64> mask_val0 = 0.0;
                simd<float, 64> mask_val1 = 0.0;

                if (q_row0 < token_len && mask_data != nullptr && mask_info.type == GGML_TYPE_I8) {
                    uint32_t mask_int = *(uint32_t *) (mask_data + q_row0 * (kv_len + 7) / 8 + k_start / 8);
                    // simd<MT, 32> raw0a = block_load<MT, 32>(mask_data + q_row0 * kv_len + k_start);
                    mask_val0.select<32, 1>(0).merge(FP32_MIN, (mask_int & mask_mask) > 0);
                    if (k_start + 32 < kv_len) {
                        //simd<MT, 32> raw0b = block_load<MT, 32>(mask_data + q_row0 * kv_len + k_start + 32);
                        mask_int = *(uint32_t *) (mask_data + q_row0 * (kv_len + 7) / 8 + (k_start + 32) / 8);
                        mask_val0.select<32, 1>(32).merge(FP32_MIN, (mask_int & mask_mask) > 0);
                    }
                }
                if (q_row1 < token_len && mask_data != nullptr && mask_info.type == GGML_TYPE_I8) {
                    uint32_t mask_int = *(uint32_t *) (mask_data + q_row1 * (kv_len + 7) / 8 + k_start / 8);
                    // simd<MT, 32> raw1a = block_load<MT, 32>(mask_data + q_row1 * kv_len + k_start);
                    mask_val1.select<32, 1>(0).merge(FP32_MIN, (mask_int & mask_mask) > 0);
                    if (k_start + 32 < kv_len) {
                        //simd<MT, 32> raw1b = block_load<MT, 32>(mask_data + q_row1 * kv_len + k_start + 32);
                        mask_int = *(uint32_t *) (mask_data + q_row1 * (kv_len + 7) / 8 + (k_start + 32) / 8);
                        mask_val1.select<32, 1>(32).merge(FP32_MIN, (mask_int & mask_mask) > 0);
                    }
                }

                // Mask out-of-range KV positions
                simd<uint32_t, 64> k_idx = base64Offset + l * loopStep;
                mask_val0.merge(FP32_MIN, k_idx >= kv_len);
                mask_val1.merge(FP32_MIN, k_idx >= kv_len);

                qkrow0 = qkrow0 + mask_val0;
                qkrow1 = qkrow1 + mask_val1;

                simd<uint16_t, 64> invalid0 = 0;
                simd<uint16_t, 64> invalid1 = 0;
                if (mask_data != nullptr && mask_info.type == GGML_TYPE_F16) {
                    invalid0 = ptl_mask::apply<64>(qkrow0, mask_data, mask_info, q_row0, k_start, kv_len, token_len);
                    invalid1 = ptl_mask::apply<64>(qkrow1, mask_data, mask_info, q_row1, k_start, kv_len, token_len);
                    qkrow0.merge(FP32_MIN, invalid0);
                    qkrow1.merge(FP32_MIN, invalid1);
                }

                float curmax0 = hmax<float, float, 64>(qkrow0);
                float curmax1 = hmax<float, float, 64>(qkrow1);
                curmax0       = curmax0 > prevmax0 ? curmax0 : prevmax0;
                curmax1       = curmax1 > prevmax1 ? curmax1 : prevmax1;
                qkrow0        = qkrow0 - curmax0;
                qkrow1        = qkrow1 - curmax1;
                qkrow0        = sycl::ext::intel::esimd::pow<float, 64, float>(2.718f, qkrow0);
                qkrow1        = sycl::ext::intel::esimd::pow<float, 64, float>(2.718f, qkrow1);
                qkrow0.merge(0.0f, invalid0);
                qkrow1.merge(0.0f, invalid1);

                simd<float, 2> qkrowSum;
                qkrowSum[0] = sycl::ext::intel::esimd::detail::sum<float, float, 64>(qkrow0);
                qkrowSum[1] = sycl::ext::intel::esimd::detail::sum<float, float, 64>(qkrow1);
                simd<float, 2> compensate;
                compensate[0]             = (l == 0) ? 1.0 : sycl::ext::intel::esimd::exp(prevmax0 - curmax0);
                compensate[1]             = (l == 0) ? 1.0 : sycl::ext::intel::esimd::exp(prevmax1 - curmax1);
                simd<float, 2> accSoftmax = slm_block_load<float, 2>(slmOffset_accSoftMax + localLinearId * 2 * sizeof(float));
                if (l == 0) {
                    accSoftmax = 0.0;
                }
                accSoftmax = accSoftmax * compensate + qkrowSum;
                slm_block_store<float, 2>(slmOffset_accSoftMax + localLinearId * 2 * sizeof(float), accSoftmax);
                slm_block_store<float, 2>(slmOffset_compensates + localLinearId * 2 * sizeof(float), compensate);
                prevmax0 = curmax0;
                prevmax1 = curmax1;

                simd<fp16, 64> qktemp0 = qkrow0;
                simd<fp16, 64> qktemp1 = qkrow1;
                int            sbidx   = localLinearId >> 2;
                int            siidx   = localLinearId & 0x3;

#pragma unroll
                for (int i = 0; i < 4; i++) {
                    slm_block_store<fp16, 16>(slmOffset_shuffled_SData + (sbidx * 8 * 64 + i * 8 * 16 + 2 * siidx * 16) * sizeof(fp16), qktemp0.select<16, 1>(i * 16));
                    slm_block_store<fp16, 16>(slmOffset_shuffled_SData + (sbidx * 8 * 64 + i * 8 * 16 + 2 * siidx * 16 + 16) * sizeof(fp16), qktemp1.select<16, 1>(i * 16));
                }

                barrier();

                if (true) {
                    // compensate
                    simd<float, 8> compensates = slm_block_load<float, 8>(slmOffset_compensates + hh * 8 * sizeof(float));

                    simd<float, 128> acc0           = 0.0;
                    simd<float, 128> acc1           = 0.0;
                    vData0                          = slm_block_load<fp16, 256>(slmOffset_shuffled_VData + (vv * 32 * 64 + 0 * 16 * 16) * sizeof(fp16));
                    sData0                          = slm_block_load<fp16, 128>(slmOffset_shuffled_SData + hh * 8 * 64 * sizeof(fp16) + 0 * 8 * 16 * sizeof(fp16));
                    acc0                            = xmx::dpas<8, 8, float, float, fp16, fp16>(acc0, vData0, sData0);
                    accResult.select<32, 1>(0 * 32) = accResult.select<32, 1>(0 * 32) * compensates[0];
                    vData4                          = slm_block_load<fp16, 256>(slmOffset_shuffled_VData + (vv * 32 * 64 + 4 * 16 * 16) * sizeof(fp16));
                    acc1                            = xmx::dpas<8, 8, float, float, fp16, fp16>(acc1, vData4, sData0);
                    accResult.select<32, 1>(1 * 32) = accResult.select<32, 1>(1 * 32) * compensates[1];

                    vData1                          = slm_block_load<fp16, 256>(slmOffset_shuffled_VData + (vv * 32 * 64 + 1 * 16 * 16) * sizeof(fp16));
                    sData1                          = slm_block_load<fp16, 128>(slmOffset_shuffled_SData + hh * 8 * 64 * sizeof(fp16) + 1 * 8 * 16 * sizeof(fp16));
                    acc0                            = xmx::dpas<8, 8, float, float, fp16, fp16>(acc0, vData1, sData1);
                    accResult.select<32, 1>(2 * 32) = accResult.select<32, 1>(2 * 32) * compensates[2];

                    vData5                          = slm_block_load<fp16, 256>(slmOffset_shuffled_VData + (vv * 32 * 64 + 5 * 16 * 16) * sizeof(fp16));
                    acc1                            = xmx::dpas<8, 8, float, float, fp16, fp16>(acc1, vData5, sData1);
                    accResult.select<32, 1>(3 * 32) = accResult.select<32, 1>(3 * 32) * compensates[3];

                    vData2                          = slm_block_load<fp16, 256>(slmOffset_shuffled_VData + (vv * 32 * 64 + 2 * 16 * 16) * sizeof(fp16));
                    sData2                          = slm_block_load<fp16, 128>(slmOffset_shuffled_SData + hh * 8 * 64 * sizeof(fp16) + 2 * 8 * 16 * sizeof(fp16));
                    acc0                            = xmx::dpas<8, 8, float, float, fp16, fp16>(acc0, vData2, sData2);
                    accResult.select<32, 1>(4 * 32) = accResult.select<32, 1>(4 * 32) * compensates[4];

                    vData6                          = slm_block_load<fp16, 256>(slmOffset_shuffled_VData + (vv * 32 * 64 + 6 * 16 * 16) * sizeof(fp16));
                    acc1                            = xmx::dpas<8, 8, float, float, fp16, fp16>(acc1, vData6, sData2);
                    accResult.select<32, 1>(5 * 32) = accResult.select<32, 1>(5 * 32) * compensates[5];

                    vData3                          = slm_block_load<fp16, 256>(slmOffset_shuffled_VData + (vv * 32 * 64 + 3 * 16 * 16) * sizeof(fp16));
                    sData3                          = slm_block_load<fp16, 128>(slmOffset_shuffled_SData + hh * 8 * 64 * sizeof(fp16) + 3 * 8 * 16 * sizeof(fp16));
                    acc0                            = xmx::dpas<8, 8, float, float, fp16, fp16>(acc0, vData3, sData3);
                    accResult.select<32, 1>(6 * 32) = accResult.select<32, 1>(6 * 32) * compensates[6];

                    vData7                          = slm_block_load<fp16, 256>(slmOffset_shuffled_VData + (vv * 32 * 64 + 7 * 16 * 16) * sizeof(fp16));
                    acc1                            = xmx::dpas<8, 8, float, float, fp16, fp16>(acc1, vData7, sData3);
                    accResult.select<32, 1>(7 * 32) = accResult.select<32, 1>(7 * 32) * compensates[7];

#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        accResult.select<16, 1>(i * 32)      = accResult.select<16, 1>(i * 32) + acc0.select<16, 1>(i * 16);
                        accResult.select<16, 1>(i * 32 + 16) = accResult.select<16, 1>(i * 32 + 16) + acc1.select<16, 1>(i * 16);
                    }
                }
            }

            simd<float, 8> accsoftmaxs = slm_block_load<float, 8>(slmOffset_accSoftMax + hh * 8 * sizeof(float));

            uint32_t outputOffset = v * 64 * q_head * 128 + h * 128;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                if (v * 64 + hh * 8 + i < token_len) {
                    simd<float, 32> temp;
                    if (accsoftmaxs[i] != 0) {
                        temp = accResult.select<32, 1>(i * 32) / accsoftmaxs[i];
                    } else {
                        temp = 0.0;
                    }
                    block_store<OT, 32>((OT *) outputs + outputOffset + (hh * 8 + i) * q_head * 128 + vv * 32, temp);
                }
            }
        });
    });
    return true;
}

bool runGQA_mat_q80_hidden256_masked_xmx_simd16(sycl::queue * q,
                                                uint8_t *     query,
                                                uint8_t *     kCache,
                                                uint8_t *     vCache,
                                                uint8_t *     mask,
                                                uint8_t *     outputs,
                                                uint32_t      token_len,
                                                uint32_t      kv_len,
                                                uint32_t      kv_head,
                                                uint32_t      q_head,
                                                float         attn_scale, ptl_gqa_mask mask_info) {
    try {
        constexpr uint32_t HIDDEN       = 256;
        constexpr uint32_t QUERY_TILE   = 64;
        constexpr uint32_t KV_TILE      = 64;
        constexpr uint32_t LOCAL_THREAD = 32;

        const uint32_t          queryTileCount = (token_len + QUERY_TILE - 1) / QUERY_TILE;
        const sycl::nd_range<2> range(sycl::range<2>(LOCAL_THREAD * q_head, queryTileCount), sycl::range<2>(LOCAL_THREAD, 1));

        q->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL [[intel::reqd_grf_size(256)]] {
                constexpr uint32_t slmOffsetQ          = 0;
                constexpr uint32_t slmOffsetKV         = slmOffsetQ + QUERY_TILE * HIDDEN * sizeof(fp16);
                constexpr uint32_t slmOffsetS          = slmOffsetKV + KV_TILE * HIDDEN * sizeof(fp16);
                constexpr uint32_t slmOffsetSoftmax    = slmOffsetS + QUERY_TILE * KV_TILE * sizeof(fp16);
                constexpr uint32_t slmOffsetCompensate = slmOffsetSoftmax + QUERY_TILE * sizeof(float);
                constexpr uint32_t slmBytes            = slmOffsetCompensate + QUERY_TILE * sizeof(float);
                static_assert(slmBytes == 74240, "unexpected hidden256 SLM layout");
                __ESIMD_NS::slm_init(slmBytes);

                const uint32_t h               = ndi.get_group(0);
                const uint32_t v               = ndi.get_group(1);
                const uint32_t lid             = ndi.get_local_linear_id();
                const uint32_t hh              = lid & 0x07;
                const uint32_t vv              = lid >> 3;
                const uint32_t queryTileBegin  = v * QUERY_TILE;
                const uint32_t kvh             = h * kv_head / q_head;
                const uint32_t queryBase       = kv_len >= token_len ? kv_len - token_len : 0;
                const uint32_t validQueryCount = queryTileBegin < token_len ? ((token_len - queryTileBegin) < QUERY_TILE ? token_len - queryTileBegin : QUERY_TILE) : 0;
                const uint32_t firstQueryPos   = queryBase + queryTileBegin;
                const uint32_t lastQueryPos    = validQueryCount == 0 ? firstQueryPos : firstQueryPos + validQueryCount - 1;

                const uint32_t kvTileCount  = (kv_len + KV_TILE - 1) / KV_TILE;
                const uint32_t maskRowBytes = (kv_len + 7) / 8;

                constexpr uint32_t inc16Data[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
                simd<uint32_t, 16> inc16(inc16Data);
                simd<uint32_t, 64> inc64;
                inc64.select<16, 1>(0)  = inc16;
                inc64.select<16, 1>(16) = inc16 + 16;
                inc64.select<16, 1>(32) = inc16 + 32;
                inc64.select<16, 1>(48) = inc16 + 48;

                // Load and shuffle Q exactly as hidden128, widened from eight
                // 16-element fragments to sixteen.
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
                    slm_block_store<fp16, 16>(slmOffsetQ + shuffledOffset, qDataBuf0.select<16, 1>(i * 16));
                    slm_block_store<fp16, 16>(slmOffsetQ + 32 * HIDDEN * sizeof(fp16) + shuffledOffset, qDataBuf1.select<16, 1>(i * 16));
                }
                barrier();

                simd<fp16, 128> qData0  = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 0 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData1  = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 1 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData2  = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 2 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData3  = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 3 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData4  = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 4 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData5  = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 5 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData6  = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 6 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData7  = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 7 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData8  = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 8 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData9  = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 9 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData10 = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 10 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData11 = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 11 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData12 = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 12 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData13 = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 13 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData14 = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 14 * 8 * 16) * sizeof(fp16));
                simd<fp16, 128> qData15 = slm_block_load<fp16, 128>(slmOffsetQ + (hh * 8 * HIDDEN + 15 * 8 * 16) * sizeof(fp16));

                simd<float, 512> accResult      = 0.0f;
                float            prevMax0       = FP32_MIN;
                float            prevMax1       = FP32_MIN;
                uint32_t         processedTiles = 0;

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

                    if (mask != nullptr) {
                        bool hasVisible = false;
#pragma unroll
                        for (uint32_t rowPart = 0; rowPart < 2; ++rowPart) {
                            const uint32_t row = queryTileBegin + lid + rowPart * LOCAL_THREAD;
                            if (row < token_len && mask_info.type == GGML_TYPE_F16) {
                                hasVisible |= ptl_mask::visible<64>(mask, mask_info, row, kvBegin, kv_len);
                            } else if (row < token_len) {
#pragma unroll
                                for (uint32_t byte = 0; byte < KV_TILE / 8; ++byte) {
                                    const uint32_t key = kvBegin + byte * 8;
                                    if (key < kv_len) {
                                        const uint32_t validBits = kv_len - key < 8 ? kv_len - key : 8;
                                        const uint32_t validMask = validBits == 8 ? 0xffu : (1u << validBits) - 1;
                                        hasVisible |= (mask[row * maskRowBytes + key / 8] & validMask) != validMask;
                                    }
                                }
                            }
                        }
                        slm_block_store<uint32_t, 1>(slmOffsetCompensate + lid * sizeof(uint32_t), simd<uint32_t, 1>(hasVisible ? 1 : 0));
                        barrier();
                        const simd<uint32_t, LOCAL_THREAD> visible     = slm_block_load<uint32_t, LOCAL_THREAD>(slmOffsetCompensate);
                        const bool                         tileVisible = hmax<uint32_t, uint32_t, LOCAL_THREAD>(visible) != 0;
                        barrier();
                        if (!tileVisible) {
                            continue;
                        }
                    }

                    // Stage K in SLM using the hidden128 gather/transposition
                    // pattern, widened from 8 to 16 fp16 values per KV row.
                    const uint32_t     kbidx      = lid >> 4;
                    const uint32_t     kiidx      = lid & 0x0f;
                    simd<fp16, HIDDEN> kDataTemp0 = 0.0f;
                    simd<fp16, HIDDEN> kDataTemp1 = 0.0f;
                    {
                        const uint32_t           cachelineSizeQ80 = kv_head * HIDDEN / 32 * 34;
                        const simd<uint32_t, 16> kReadIndex0      = kvBegin + kbidx * 16 + inc16;
                        const simd<uint32_t, 16> kReadIndex1      = kReadIndex0 + 32;
                        const simd<uint32_t, 16> quantOffset0     = kReadIndex0 * cachelineSizeQ80 + kvh * HIDDEN + kiidx * 16;
                        const simd<uint32_t, 16> quantOffset1     = quantOffset0 + 32 * cachelineSizeQ80;
                        const simd<uint32_t, 16> scaleOffset0     = kReadIndex0 * cachelineSizeQ80 + kv_head * HIDDEN + (kvh * 8 + kiidx / 2) * sizeof(fp16);
                        const simd<uint32_t, 16> scaleOffset1     = scaleOffset0 + 32 * cachelineSizeQ80;
                        simd<int8_t, HIDDEN>     kRaw0            = 0;
                        simd<int8_t, HIDDEN>     kRaw1            = 0;
                        simd<fp16, 16>           kScale0          = 0.0f;
                        simd<fp16, 16>           kScale1          = 0.0f;
                        kRaw0.template bit_cast_view<uint32_t>()  = gather<uint32_t, 64, 4>(reinterpret_cast<uint32_t *>(kCache), quantOffset0, kReadIndex0 < kv_len);
                        kRaw1.template bit_cast_view<uint32_t>()  = gather<uint32_t, 64, 4>(reinterpret_cast<uint32_t *>(kCache), quantOffset1, kReadIndex1 < kv_len);
                        kScale0                                   = gather<fp16, 16, 1>(reinterpret_cast<fp16 *>(kCache), scaleOffset0, kReadIndex0 < kv_len);
                        kScale1                                   = gather<fp16, 16, 1>(reinterpret_cast<fp16 *>(kCache), scaleOffset1, kReadIndex1 < kv_len);
                        kScale0.merge(0.0f, kReadIndex0 >= kv_len);
                        kScale1.merge(0.0f, kReadIndex1 >= kv_len);

                        simd<fp16, 32> kScaleTemp0;
                        simd<fp16, 32> kScaleTemp1;
                        kScaleTemp0.select<16, 2>(0) = kScale0;
                        kScaleTemp0.select<16, 2>(1) = kScale0;
                        kScaleTemp1.select<16, 2>(0) = kScale1;
                        kScaleTemp1.select<16, 2>(1) = kScale1;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            simd<int8_t, 32> kRawTemp;
                            kRawTemp.template bit_cast_view<uint16_t>() = kRaw0.template bit_cast_view<uint16_t>().select<16, 2>(i * 32);
                            kDataTemp0.select<32, 1>(i * 64)            = kScaleTemp0 * kRawTemp;
                            kRawTemp.template bit_cast_view<uint16_t>() = kRaw0.template bit_cast_view<uint16_t>().select<16, 2>(i * 32 + 1);
                            kDataTemp0.select<32, 1>(i * 64 + 32)       = kScaleTemp0 * kRawTemp;
                            kRawTemp.template bit_cast_view<uint16_t>() = kRaw1.template bit_cast_view<uint16_t>().select<16, 2>(i * 32);
                            kDataTemp1.select<32, 1>(i * 64)            = kScaleTemp1 * kRawTemp;
                            kRawTemp.template bit_cast_view<uint16_t>() = kRaw1.template bit_cast_view<uint16_t>().select<16, 2>(i * 32 + 1);
                            kDataTemp1.select<32, 1>(i * 64 + 32)       = kScaleTemp1 * kRawTemp;
                        }
                    }
                    slm_block_store<fp16, HIDDEN>(slmOffsetKV + lid * HIDDEN * sizeof(fp16), kDataTemp0);
                    slm_block_store<fp16, HIDDEN>(slmOffsetKV + (lid + 32) * HIDDEN * sizeof(fp16), kDataTemp1);
                    barrier();

                    // Q*K^T: sixteen explicitly named DPAS fragments.
                    simd<float, 128> qkAcc = 0.0f;
                    if (kvBegin + vv * 16 < kv_len) {
                        simd<fp16, 256> kData0  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 0 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData0, qData0);
                        simd<fp16, 256> kData1  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 1 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData1, qData1);
                        simd<fp16, 256> kData2  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 2 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData2, qData2);
                        simd<fp16, 256> kData3  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 3 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData3, qData3);
                        simd<fp16, 256> kData4  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 4 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData4, qData4);
                        simd<fp16, 256> kData5  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 5 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData5, qData5);
                        simd<fp16, 256> kData6  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 6 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData6, qData6);
                        simd<fp16, 256> kData7  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 7 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData7, qData7);
                        simd<fp16, 256> kData8  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 8 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData8, qData8);
                        simd<fp16, 256> kData9  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 9 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData9, qData9);
                        simd<fp16, 256> kData10 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 10 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData10, qData10);
                        simd<fp16, 256> kData11 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 11 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData11, qData11);
                        simd<fp16, 256> kData12 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 12 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData12, qData12);
                        simd<fp16, 256> kData13 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 13 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData13, qData13);
                        simd<fp16, 256> kData14 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 14 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData14, qData14);
                        simd<fp16, 256> kData15 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 16 * HIDDEN + 15 * 16 * 16) * sizeof(fp16));
                        qkAcc                   = xmx::dpas<8, 8, float, float, fp16, fp16>(qkAcc, kData15, qData15);
                    }
                    // Reuse Q SLM for QK output after Q is resident in GRF.
                    slm_block_store<float, 128>(slmOffsetQ + lid * 128 * sizeof(float), qkAcc);
                    barrier();

                    const uint32_t  row0    = queryTileBegin + lid * 2;
                    const uint32_t  row1    = row0 + 1;
                    const bool      active0 = row0 < token_len;
                    const bool      active1 = row1 < token_len;
                    simd<float, 64> qkRow0;
                    simd<float, 64> qkRow1;
                    qkRow0.select<16, 1>(0)  = slm_block_load<float, 16>(slmOffsetQ + (0 * 16 * KV_TILE + lid * 32) * sizeof(float));
                    qkRow0.select<16, 1>(16) = slm_block_load<float, 16>(slmOffsetQ + (1 * 16 * KV_TILE + lid * 32) * sizeof(float));
                    qkRow0.select<16, 1>(32) = slm_block_load<float, 16>(slmOffsetQ + (2 * 16 * KV_TILE + lid * 32) * sizeof(float));
                    qkRow0.select<16, 1>(48) = slm_block_load<float, 16>(slmOffsetQ + (3 * 16 * KV_TILE + lid * 32) * sizeof(float));
                    qkRow1.select<16, 1>(0)  = slm_block_load<float, 16>(slmOffsetQ + (0 * 16 * KV_TILE + lid * 32 + 16) * sizeof(float));
                    qkRow1.select<16, 1>(16) = slm_block_load<float, 16>(slmOffsetQ + (1 * 16 * KV_TILE + lid * 32 + 16) * sizeof(float));
                    qkRow1.select<16, 1>(32) = slm_block_load<float, 16>(slmOffsetQ + (2 * 16 * KV_TILE + lid * 32 + 16) * sizeof(float));
                    qkRow1.select<16, 1>(48) = slm_block_load<float, 16>(slmOffsetQ + (3 * 16 * KV_TILE + lid * 32 + 16) * sizeof(float));
                    qkRow0 *= attn_scale;
                    qkRow1 *= attn_scale;

                    simd<uint32_t, 64> keyIndex = inc64 + kvBegin;
                    simd<uint16_t, 64> invalid0 = 0;
                    simd<uint16_t, 64> invalid1 = 0;

                    if (active0) {
                        if (mask != nullptr && mask_info.type == GGML_TYPE_I8) {
                            simd<uint8_t, 8> maskBytes = 0;
                            const uint32_t   maskByte  = kvBegin / 8;
                            if (maskRowBytes % 8 == 0) {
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
                        const uint32_t queryPos       = queryBase + row0;
                        const uint32_t rowWindowBegin = 0;
                        invalid0.merge(1, keyIndex >= kv_len);
                    } else {
                        invalid0 = 1;
                    }

                    if (active1) {
                        if (mask != nullptr && mask_info.type == GGML_TYPE_I8) {
                            simd<uint8_t, 8> maskBytes = 0;
                            const uint32_t   maskByte  = kvBegin / 8;
                            if (maskRowBytes % 8 == 0) {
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
                        const uint32_t queryPos       = queryBase + row1;
                        const uint32_t rowWindowBegin = 0;
                        invalid1.merge(1, keyIndex >= kv_len);
                    } else {
                        invalid1 = 1;
                    }

                    if (mask != nullptr && mask_info.type == GGML_TYPE_F16) {
                        invalid0 |= ptl_mask::apply<64>(qkRow0, mask, mask_info, row0, kvBegin, kv_len, token_len);
                        invalid1 |= ptl_mask::apply<64>(qkRow1, mask, mask_info, row1, kvBegin, kv_len, token_len);
                    }
                    qkRow0.merge(FP32_MIN, invalid0);
                    qkRow1.merge(FP32_MIN, invalid1);
                    float currentMax0 = hmax<float, float, 64>(qkRow0);
                    float currentMax1 = hmax<float, float, 64>(qkRow1);
                    currentMax0       = currentMax0 > prevMax0 ? currentMax0 : prevMax0;
                    currentMax1       = currentMax1 > prevMax1 ? currentMax1 : prevMax1;
                    qkRow0            = sycl::ext::intel::esimd::exp(qkRow0 - currentMax0);
                    qkRow1            = sycl::ext::intel::esimd::exp(qkRow1 - currentMax1);
                    // Exact zero for masked lanes; avoids exp(FP32_MIN-FP32_MIN)
                    // contributing one when a complete tile is masked.
                    qkRow0.merge(0.0f, invalid0);
                    qkRow1.merge(0.0f, invalid1);

                    simd<float, 2> compensate;
                    compensate[0]             = processedTiles == 0 ? 1.0f : sycl::ext::intel::esimd::exp(prevMax0 - currentMax0);
                    compensate[1]             = processedTiles == 0 ? 1.0f : sycl::ext::intel::esimd::exp(prevMax1 - currentMax1);
                    simd<float, 2> softmaxSum = processedTiles == 0 ? simd<float, 2>(0.0f) : slm_block_load<float, 2>(slmOffsetSoftmax + lid * 2 * sizeof(float));
                    softmaxSum[0]             = softmaxSum[0] * compensate[0] + sycl::ext::intel::esimd::detail::sum<float, float, 64>(qkRow0);
                    softmaxSum[1]             = softmaxSum[1] * compensate[1] + sycl::ext::intel::esimd::detail::sum<float, float, 64>(qkRow1);
                    slm_block_store<float, 2>(slmOffsetSoftmax + lid * 2 * sizeof(float), softmaxSum);
                    slm_block_store<float, 2>(slmOffsetCompensate + lid * 2 * sizeof(float), compensate);
                    prevMax0 = currentMax0;
                    prevMax1 = currentMax1;
                    ++processedTiles;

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
                    barrier();

                    // K is dead. Overwrite the same SLM region with V.
                    const uint32_t     vIndex0    = kvBegin + lid * 2;
                    const uint32_t     vIndex1    = vIndex0 + 1;
                    simd<fp16, HIDDEN> vDataTemp0 = 0.0f;
                    simd<fp16, HIDDEN> vDataTemp1 = 0.0f;
                    {
                        const uint32_t cachelineSizeQ80 = kv_head * HIDDEN / 32 * 34;
                        if (vIndex0 < kv_len) {
                            const uint32_t       tokenOffset = vIndex0 * cachelineSizeQ80;
                            simd<int8_t, HIDDEN> vRaw        = block_load<int8_t, HIDDEN>(reinterpret_cast<int8_t *>(vCache) + tokenOffset + kvh * HIDDEN);
                            simd<fp16, 8>        vScale      = block_load<fp16, 8>(reinterpret_cast<fp16 *>(vCache + tokenOffset + kv_head * HIDDEN) + kvh * 8);
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                vDataTemp0.select<32, 1>(i * 32) = vScale[i] * vRaw.select<32, 1>(i * 32);
                            }
                        }
                        if (vIndex1 < kv_len) {
                            const uint32_t       tokenOffset = vIndex1 * cachelineSizeQ80;
                            simd<int8_t, HIDDEN> vRaw        = block_load<int8_t, HIDDEN>(reinterpret_cast<int8_t *>(vCache) + tokenOffset + kvh * HIDDEN);
                            simd<fp16, 8>        vScale      = block_load<fp16, 8>(reinterpret_cast<fp16 *>(vCache + tokenOffset + kv_head * HIDDEN) + kvh * 8);
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                vDataTemp1.select<32, 1>(i * 32) = vScale[i] * vRaw.select<32, 1>(i * 32);
                            }
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        simd<fp16, 32> temp;
                        temp.select<16, 2>(0) = vDataTemp0.select<16, 1>(i * 16);
                        temp.select<16, 2>(1) = vDataTemp1.select<16, 1>(i * 16);
                        slm_block_store<fp16, 32>(slmOffsetKV + (lid * 2 * 16 + i * 16 * KV_TILE) * sizeof(fp16), temp);
                    }
                    barrier();

                    simd<float, 8> compensates = slm_block_load<float, 8>(slmOffsetCompensate + hh * 8 * sizeof(float));
                    accResult.select<64, 1>(0 * 64) *= (float) compensates[0];
                    accResult.select<64, 1>(1 * 64) *= (float) compensates[1];
                    accResult.select<64, 1>(2 * 64) *= (float) compensates[2];
                    accResult.select<64, 1>(3 * 64) *= (float) compensates[3];
                    accResult.select<64, 1>(4 * 64) *= (float) compensates[4];
                    accResult.select<64, 1>(5 * 64) *= (float) compensates[5];
                    accResult.select<64, 1>(6 * 64) *= (float) compensates[6];
                    accResult.select<64, 1>(7 * 64) *= (float) compensates[7];

                    // Softmax*V: four explicit accumulators produce the 64
                    // output columns owned by vv.
                    simd<float, 128> acc0   = 0.0f;
                    simd<float, 128> acc1   = 0.0f;
                    simd<float, 128> acc2   = 0.0f;
                    simd<float, 128> acc3   = 0.0f;
                    simd<fp16, 128>  sData0 = slm_block_load<fp16, 128>(slmOffsetS + (hh * 8 * KV_TILE + 0 * 8 * 16) * sizeof(fp16));
                    simd<fp16, 256>  vData0 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 0 * 16 * 16) * sizeof(fp16));
                    acc0                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc0, vData0, sData0);
                    simd<fp16, 256> vData4  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 4 * 16 * 16) * sizeof(fp16));
                    acc1                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc1, vData4, sData0);
                    simd<fp16, 256> vData8  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 8 * 16 * 16) * sizeof(fp16));
                    acc2                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc2, vData8, sData0);
                    simd<fp16, 256> vData12 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 12 * 16 * 16) * sizeof(fp16));
                    acc3                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc3, vData12, sData0);
                    simd<fp16, 128> sData1  = slm_block_load<fp16, 128>(slmOffsetS + (hh * 8 * KV_TILE + 1 * 8 * 16) * sizeof(fp16));
                    simd<fp16, 256> vData1  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 1 * 16 * 16) * sizeof(fp16));
                    acc0                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc0, vData1, sData1);
                    simd<fp16, 256> vData5  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 5 * 16 * 16) * sizeof(fp16));
                    acc1                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc1, vData5, sData1);
                    simd<fp16, 256> vData9  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 9 * 16 * 16) * sizeof(fp16));
                    acc2                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc2, vData9, sData1);
                    simd<fp16, 256> vData13 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 13 * 16 * 16) * sizeof(fp16));
                    acc3                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc3, vData13, sData1);
                    simd<fp16, 128> sData2  = slm_block_load<fp16, 128>(slmOffsetS + (hh * 8 * KV_TILE + 2 * 8 * 16) * sizeof(fp16));
                    simd<fp16, 256> vData2  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 2 * 16 * 16) * sizeof(fp16));
                    acc0                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc0, vData2, sData2);
                    simd<fp16, 256> vData6  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 6 * 16 * 16) * sizeof(fp16));
                    acc1                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc1, vData6, sData2);
                    simd<fp16, 256> vData10 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 10 * 16 * 16) * sizeof(fp16));
                    acc2                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc2, vData10, sData2);
                    simd<fp16, 256> vData14 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 14 * 16 * 16) * sizeof(fp16));
                    acc3                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc3, vData14, sData2);
                    simd<fp16, 128> sData3  = slm_block_load<fp16, 128>(slmOffsetS + (hh * 8 * KV_TILE + 3 * 8 * 16) * sizeof(fp16));
                    simd<fp16, 256> vData3  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 3 * 16 * 16) * sizeof(fp16));
                    acc0                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc0, vData3, sData3);
                    simd<fp16, 256> vData7  = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 7 * 16 * 16) * sizeof(fp16));
                    acc1                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc1, vData7, sData3);
                    simd<fp16, 256> vData11 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 11 * 16 * 16) * sizeof(fp16));
                    acc2                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc2, vData11, sData3);
                    simd<fp16, 256> vData15 = slm_block_load<fp16, 256>(slmOffsetKV + (vv * 64 * KV_TILE + 15 * 16 * 16) * sizeof(fp16));
                    acc3                    = xmx::dpas<8, 8, float, float, fp16, fp16>(acc3, vData15, sData3);

                    accResult.select<16, 1>(0 * 64 + 0 * 16) += acc0.select<16, 1>(0 * 16);
                    accResult.select<16, 1>(0 * 64 + 1 * 16) += acc1.select<16, 1>(0 * 16);
                    accResult.select<16, 1>(0 * 64 + 2 * 16) += acc2.select<16, 1>(0 * 16);
                    accResult.select<16, 1>(0 * 64 + 3 * 16) += acc3.select<16, 1>(0 * 16);
                    accResult.select<16, 1>(1 * 64 + 0 * 16) += acc0.select<16, 1>(1 * 16);
                    accResult.select<16, 1>(1 * 64 + 1 * 16) += acc1.select<16, 1>(1 * 16);
                    accResult.select<16, 1>(1 * 64 + 2 * 16) += acc2.select<16, 1>(1 * 16);
                    accResult.select<16, 1>(1 * 64 + 3 * 16) += acc3.select<16, 1>(1 * 16);
                    accResult.select<16, 1>(2 * 64 + 0 * 16) += acc0.select<16, 1>(2 * 16);
                    accResult.select<16, 1>(2 * 64 + 1 * 16) += acc1.select<16, 1>(2 * 16);
                    accResult.select<16, 1>(2 * 64 + 2 * 16) += acc2.select<16, 1>(2 * 16);
                    accResult.select<16, 1>(2 * 64 + 3 * 16) += acc3.select<16, 1>(2 * 16);
                    accResult.select<16, 1>(3 * 64 + 0 * 16) += acc0.select<16, 1>(3 * 16);
                    accResult.select<16, 1>(3 * 64 + 1 * 16) += acc1.select<16, 1>(3 * 16);
                    accResult.select<16, 1>(3 * 64 + 2 * 16) += acc2.select<16, 1>(3 * 16);
                    accResult.select<16, 1>(3 * 64 + 3 * 16) += acc3.select<16, 1>(3 * 16);
                    accResult.select<16, 1>(4 * 64 + 0 * 16) += acc0.select<16, 1>(4 * 16);
                    accResult.select<16, 1>(4 * 64 + 1 * 16) += acc1.select<16, 1>(4 * 16);
                    accResult.select<16, 1>(4 * 64 + 2 * 16) += acc2.select<16, 1>(4 * 16);
                    accResult.select<16, 1>(4 * 64 + 3 * 16) += acc3.select<16, 1>(4 * 16);
                    accResult.select<16, 1>(5 * 64 + 0 * 16) += acc0.select<16, 1>(5 * 16);
                    accResult.select<16, 1>(5 * 64 + 1 * 16) += acc1.select<16, 1>(5 * 16);
                    accResult.select<16, 1>(5 * 64 + 2 * 16) += acc2.select<16, 1>(5 * 16);
                    accResult.select<16, 1>(5 * 64 + 3 * 16) += acc3.select<16, 1>(5 * 16);
                    accResult.select<16, 1>(6 * 64 + 0 * 16) += acc0.select<16, 1>(6 * 16);
                    accResult.select<16, 1>(6 * 64 + 1 * 16) += acc1.select<16, 1>(6 * 16);
                    accResult.select<16, 1>(6 * 64 + 2 * 16) += acc2.select<16, 1>(6 * 16);
                    accResult.select<16, 1>(6 * 64 + 3 * 16) += acc3.select<16, 1>(6 * 16);
                    accResult.select<16, 1>(7 * 64 + 0 * 16) += acc0.select<16, 1>(7 * 16);
                    accResult.select<16, 1>(7 * 64 + 1 * 16) += acc1.select<16, 1>(7 * 16);
                    accResult.select<16, 1>(7 * 64 + 2 * 16) += acc2.select<16, 1>(7 * 16);
                    accResult.select<16, 1>(7 * 64 + 3 * 16) += acc3.select<16, 1>(7 * 16);
                    barrier();
                }

                simd<float, 8> softmaxSums  = processedTiles == 0 ? simd<float, 8>(0.0f) : slm_block_load<float, 8>(slmOffsetSoftmax + hh * 8 * sizeof(float));
                const uint32_t outputOffset = (queryTileBegin * q_head + h) * HIDDEN;

                for (int i = 0; i < 8; ++i) {
                    simd<float, 64> temp = 0.0f;
                    if (softmaxSums[i] != 0.0f) {
                        temp = accResult.select<64, 1>(i * 64) / softmaxSums[i];
                    }
                    const uint32_t outputRow = queryTileBegin + hh * 8 + i;
                    if (outputRow < token_len) {
                        block_store<float, 64>(reinterpret_cast<float *>(outputs) + outputOffset + (hh * 8 + i) * q_head * HIDDEN + vv * 64, temp);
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

bool runGQA_mat_q80_hidden512_masked_xmx_simd16(sycl::queue * q,
                                                uint8_t *     query,
                                                uint8_t *     kCache,
                                                uint8_t *     vCache,
                                                uint8_t *     mask,
                                                uint8_t *     outputs,
                                                uint32_t      token_len,
                                                uint32_t      kv_len,
                                                uint32_t      kv_head,
                                                uint32_t      q_head,
                                                float         attn_scale, ptl_gqa_mask mask_info) {
    try {
        constexpr uint32_t HIDDEN       = 512;
        constexpr uint32_t LOCAL_THREAD = 16;
        constexpr uint32_t TOKEN_TILE   = 16;
        constexpr uint32_t KV_TILE      = 32;

        constexpr uint32_t SLM_Q_PARTIAL       = 0;
        constexpr uint32_t SLM_Q_PARTIAL_BYTES = 16 * 1024;

        constexpr uint32_t SLM_K_V       = SLM_Q_PARTIAL + SLM_Q_PARTIAL_BYTES;
        constexpr uint32_t SLM_K_V_BYTES = 32 * 1024;

        constexpr uint32_t SLM_S       = SLM_K_V + SLM_K_V_BYTES;
        constexpr uint32_t SLM_S_BYTES = 2 * 2 * 128 * sizeof(fp16);  // 16q x 32k

        constexpr uint32_t SLM_COMP       = SLM_S + SLM_S_BYTES;
        constexpr uint32_t SLM_COMP_BYTES = 16 * sizeof(float);

        constexpr uint32_t SLM_SUM       = SLM_COMP + SLM_COMP_BYTES;
        constexpr uint32_t SLM_SUM_BYTES = 16 * sizeof(float);

        constexpr uint32_t SLM_BYTES = SLM_SUM + SLM_SUM_BYTES;

        static_assert(SLM_BYTES == 50304, "unexpected hidden512 SLM budget");
        static_assert(SLM_BYTES < 64 * 1024, "hidden512 optimized kernel must stay below 64KiB SLM");

        if (token_len == 0 || kv_len == 0 || kv_head == 0 || q_head == 0) {
            return true;
        }

        const uint32_t          v_thread_num = (token_len + TOKEN_TILE - 1) / TOKEN_TILE;
        const sycl::range<2>    global_range(LOCAL_THREAD * q_head, v_thread_num);
        const sycl::range<2>    local_range(LOCAL_THREAD, 1);
        const sycl::nd_range<2> range(global_range, local_range);

        q->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL [[intel::reqd_grf_size(256)]] {
                __ESIMD_NS::slm_init(SLM_BYTES);

                const uint32_t qh          = ndi.get_group(0);
                const uint32_t token_block = ndi.get_group(1) * TOKEN_TILE;
                const uint32_t lane        = ndi.get_local_linear_id();

                // 16 WI mapping selected for hidden512:
                //   q_group    : two 8-row DPAS-A tiles
                //   out_part   : eight 64-column SV tiles per q_group
                //   key_half   : two 16-key halves inside KV_TILE=32
                //   depth_part : four hidden128 QK reduction partitions
                // q_group is also the cooperative 64-hidden K-load subpartition.
                const uint32_t q_group        = lane >> 3;      // 0..1
                const uint32_t out_part       = lane & 7;       // 0..7
                const uint32_t key_half       = out_part & 1;   // 0..1
                const uint32_t depth_part     = out_part >> 1;  // 0..3
                const uint32_t stage_q_group  = q_group;
                const uint32_t q_row_in_group = out_part;
                const uint32_t query_row      = token_block + lane;

                const uint32_t kvh            = qh * kv_head / q_head;
                const uint32_t mask_row_bytes = (kv_len + 7) / 8;
                const uint32_t start_pos      = kv_len >= token_len ? kv_len - token_len : 0;

                // -------- Stage Q exactly once, in 8x16 DPAS-A fragment order. --------
                const uint32_t  q_offset = (query_row * q_head + qh) * HIDDEN;
                simd<fp16, 128> qBuf     = 0.0f;

                // Q[0:128] -> 8 x 16 DPAS-A fragments.
                qBuf = 0.0f;
                if (query_row < token_len) {
                    qBuf = block_load<float, 128>(reinterpret_cast<float *>(query) + q_offset + 0);
                }
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 0) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(0));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 1) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(16));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 2) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(32));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 3) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(48));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 4) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(64));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 5) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(80));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 6) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(96));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 7) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(112));
                // Q[128:256] -> 8 x 16 DPAS-A fragments.
                qBuf = 0.0f;
                if (query_row < token_len) {
                    qBuf = block_load<float, 128>(reinterpret_cast<float *>(query) + q_offset + 128);
                }
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 8) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(0));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 9) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(16));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 10) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(32));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 11) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(48));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 12) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(64));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 13) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(80));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 14) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(96));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 15) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(112));
                // Q[256:384] -> 8 x 16 DPAS-A fragments.
                qBuf = 0.0f;
                if (query_row < token_len) {
                    qBuf = block_load<float, 128>(reinterpret_cast<float *>(query) + q_offset + 256);
                }
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 16) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(0));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 17) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(16));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 18) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(32));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 19) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(48));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 20) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(64));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 21) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(80));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 22) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(96));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 23) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(112));
                // Q[384:512] -> 8 x 16 DPAS-A fragments.
                qBuf = 0.0f;
                if (query_row < token_len) {
                    qBuf = block_load<float, 128>(reinterpret_cast<float *>(query) + q_offset + 384);
                }
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 24) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(0));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 25) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(16));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 26) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(32));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 27) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(48));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 28) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(64));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 29) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(80));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 30) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(96));
                slm_block_store<fp16, 16>(SLM_Q_PARTIAL + ((stage_q_group * 32 + 31) * 128 + q_row_in_group * 16) * sizeof(fp16), qBuf.select<16, 1>(112));

                barrier();

                // Every lane retains eight 8x16 Q fragments (128 hidden values per
                // query row group) in GRF across the complete KV tile loop.
                const uint32_t q_fragment_base = SLM_Q_PARTIAL + ((q_group * 32 + depth_part * 8) * 128) * sizeof(fp16);

                simd<fp16, 128> qData0 = slm_block_load<fp16, 128>(q_fragment_base + 0 * 128 * sizeof(fp16));
                simd<fp16, 128> qData1 = slm_block_load<fp16, 128>(q_fragment_base + 1 * 128 * sizeof(fp16));
                simd<fp16, 128> qData2 = slm_block_load<fp16, 128>(q_fragment_base + 2 * 128 * sizeof(fp16));
                simd<fp16, 128> qData3 = slm_block_load<fp16, 128>(q_fragment_base + 3 * 128 * sizeof(fp16));
                simd<fp16, 128> qData4 = slm_block_load<fp16, 128>(q_fragment_base + 4 * 128 * sizeof(fp16));
                simd<fp16, 128> qData5 = slm_block_load<fp16, 128>(q_fragment_base + 5 * 128 * sizeof(fp16));
                simd<fp16, 128> qData6 = slm_block_load<fp16, 128>(q_fragment_base + 6 * 128 * sizeof(fp16));
                simd<fp16, 128> qData7 = slm_block_load<fp16, 128>(q_fragment_base + 7 * 128 * sizeof(fp16));

                // No work-item may overwrite Q SLM with QK partials until all
                // Q fragments have been pulled into GRF.
                barrier();

                // SV ownership: each lane owns 8 query rows x 64 hidden outputs.
                // out_part is already unique inside each 8-WI q_group.
                const uint32_t sv_q_group     = q_group;
                const uint32_t out_group_base = out_part * 4;  // four 16-col tiles

                simd<float, 128> outAcc0 = 0.0f;
                simd<float, 128> outAcc1 = 0.0f;
                simd<float, 128> outAcc2 = 0.0f;
                simd<float, 128> outAcc3 = 0.0f;

                // Softmax state belongs to the physical query row represented by
                // lane during the row-wise reduction phase.
                float prev_max    = FP32_MIN;
                float running_sum = 0.0f;

                simd<uint32_t, 16> base16 = 0;
                base16[0]                 = 0;
                base16[1]                 = 1;
                base16[2]                 = 2;
                base16[3]                 = 3;
                base16[4]                 = 4;
                base16[5]                 = 5;
                base16[6]                 = 6;
                base16[7]                 = 7;
                base16[8]                 = 8;
                base16[9]                 = 9;
                base16[10]                = 10;
                base16[11]                = 11;
                base16[12]                = 12;
                base16[13]                = 13;
                base16[14]                = 14;
                base16[15]                = 15;

                simd<uint32_t, 16> shifter = 0;
                shifter[0]                 = 1u << 0;
                shifter[1]                 = 1u << 1;
                shifter[2]                 = 1u << 2;
                shifter[3]                 = 1u << 3;
                shifter[4]                 = 1u << 4;
                shifter[5]                 = 1u << 5;
                shifter[6]                 = 1u << 6;
                shifter[7]                 = 1u << 7;
                shifter[8]                 = 1u << 8;
                shifter[9]                 = 1u << 9;
                shifter[10]                = 1u << 10;
                shifter[11]                = 1u << 11;
                shifter[12]                = 1u << 12;
                shifter[13]                = 1u << 13;
                shifter[14]                = 1u << 14;
                shifter[15]                = 1u << 15;

                const uint32_t remaining_rows   = token_block < token_len ? token_len - token_block : 0;
                const uint32_t valid_rows       = remaining_rows < TOKEN_TILE ? remaining_rows : TOKEN_TILE;
                const uint32_t first_q_abs      = start_pos + token_block;
                const uint32_t requested_kv_end = first_q_abs + valid_rows;
                const uint32_t kv_compute_end   = kv_len;

                uint32_t earliest_k = 0;

                // This is the important SWA optimization: whole KV tiles before
                // the earliest window position are skipped before K/V loads and
                // before either DPAS phase.
                const uint32_t kv_tile_begin = (earliest_k / KV_TILE) * KV_TILE;

                for (uint32_t kv_base = kv_tile_begin; kv_base < kv_compute_end; kv_base += KV_TILE) {
                    if (mask != nullptr) {
                        bool           has_visible = false;
                        const uint32_t row         = token_block + lane;
                        if (row < token_len && mask_info.type == GGML_TYPE_F16) {
                            has_visible = ptl_mask::visible<KV_TILE>(mask, mask_info, row, kv_base, kv_len);
                        } else if (row < token_len) {
#pragma unroll
                            for (uint32_t byte = 0; byte < KV_TILE / 8; ++byte) {
                                const uint32_t key = kv_base + byte * 8;
                                if (key < kv_len) {
                                    const uint32_t valid_bits = kv_len - key < 8 ? kv_len - key : 8;
                                    const uint32_t valid_mask = valid_bits == 8 ? 0xffu : (1u << valid_bits) - 1;
                                    has_visible |= (mask[row * mask_row_bytes + key / 8] & valid_mask) != valid_mask;
                                }
                            }
                        }
                        slm_block_store<uint32_t, 1>(SLM_COMP + lane * sizeof(uint32_t), simd<uint32_t, 1>(has_visible ? 1 : 0));
                        barrier();
                        const simd<uint32_t, LOCAL_THREAD> visible      = slm_block_load<uint32_t, LOCAL_THREAD>(SLM_COMP);
                        const bool                         tile_visible = hmax<uint32_t, uint32_t, LOCAL_THREAD>(visible) != 0;
                        barrier();
                        if (!tile_visible) {
                            continue;
                        }
                    }

                    // -------- K staging: cooperative hidden128 partition load. --------
                    // For a fixed (key_half, depth_part), q_group 0/1 load
                    // hidden[0:64] / hidden[64:128] respectively. The two
                    // lanes therefore stage the full 16-key x hidden128 operand
                    // without duplicate global K traffic.
                    const uint32_t     cacheline_size_q80 = kv_head * HIDDEN / 32 * 34;
                    simd<uint32_t, 16> k_token_idx        = base16 + kv_base + key_half * 16;

                    const uint32_t k_group_base    = SLM_K_V + ((depth_part * 2 + key_half) * 16 * 128) * sizeof(fp16);
                    const uint32_t k_load_sub_base = q_group * 8 * 128 * sizeof(fp16);

                    const uint32_t hidden_base = depth_part * 128 + q_group * 64;
#pragma unroll
                    for (int chunk = 0; chunk < 8; ++chunk) {
                        const uint32_t           hidden_offset   = hidden_base + chunk * 8;
                        const simd<uint32_t, 16> quant_offsets   = k_token_idx * cacheline_size_q80 + kvh * HIDDEN + hidden_offset;
                        const simd<uint32_t, 16> scale_offsets   = k_token_idx * cacheline_size_q80 + kv_head * HIDDEN + (kvh * 16 + hidden_offset / 32) * sizeof(fp16);
                        simd<int8_t, 128>        k_raw           = 0;
                        simd<fp16, 16>           k_scale         = 0.0f;
                        k_raw.template bit_cast_view<uint32_t>() = gather<uint32_t, 32, 2>(reinterpret_cast<uint32_t *>(kCache), quant_offsets, k_token_idx < kv_len);
                        k_scale                                  = gather<fp16, 16, 1>(reinterpret_cast<fp16 *>(kCache), scale_offsets, k_token_idx < kv_len);
                        k_scale.merge(0.0f, k_token_idx >= kv_len);

                        simd<fp16, 32> scale_temp;
                        scale_temp.select<16, 2>(0) = k_scale;
                        scale_temp.select<16, 2>(1) = k_scale;
                        simd<fp16, 128> k_pack      = 0.0f;
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            simd<int8_t, 32> raw_temp;
                            raw_temp.template bit_cast_view<uint16_t>() = k_raw.template bit_cast_view<uint16_t>().select<16, 2>(i * 32);
                            k_pack.select<32, 1>(i * 64)                = scale_temp * raw_temp;
                            raw_temp.template bit_cast_view<uint16_t>() = k_raw.template bit_cast_view<uint16_t>().select<16, 2>(i * 32 + 1);
                            k_pack.select<32, 1>(i * 64 + 32)           = scale_temp * raw_temp;
                        }
                        slm_block_store<fp16, 128>(k_group_base + k_load_sub_base + chunk * 128 * sizeof(fp16), k_pack);
                    }

                    barrier();

                    // -------- QK: hidden128 partial, eight K16 DPAS operations. --------
                    // Each lane computes one 8q x 16k partial. Four depth_part
                    // values are reduced later for each key_half. This keeps all
                    // 16 WI active while cutting partial SLM traffic in half vs
                    // an 8 x hidden64 reduction.
                    simd<float, 128> qkPart = 0.0f;

                    const uint32_t k_part_base = SLM_K_V + ((depth_part * 2 + key_half) * 16 * 128) * sizeof(fp16);

                    simd<fp16, 256> kData = slm_block_load<fp16, 256>(k_part_base + 0 * 128 * sizeof(fp16));
                    qkPart                = xmx::dpas<8, 8, float, float, fp16, fp16>(qkPart, kData, qData0);
                    kData                 = slm_block_load<fp16, 256>(k_part_base + 2 * 128 * sizeof(fp16));
                    qkPart                = xmx::dpas<8, 8, float, float, fp16, fp16>(qkPart, kData, qData1);
                    kData                 = slm_block_load<fp16, 256>(k_part_base + 4 * 128 * sizeof(fp16));
                    qkPart                = xmx::dpas<8, 8, float, float, fp16, fp16>(qkPart, kData, qData2);
                    kData                 = slm_block_load<fp16, 256>(k_part_base + 6 * 128 * sizeof(fp16));
                    qkPart                = xmx::dpas<8, 8, float, float, fp16, fp16>(qkPart, kData, qData3);
                    kData                 = slm_block_load<fp16, 256>(k_part_base + 8 * 128 * sizeof(fp16));
                    qkPart                = xmx::dpas<8, 8, float, float, fp16, fp16>(qkPart, kData, qData4);
                    kData                 = slm_block_load<fp16, 256>(k_part_base + 10 * 128 * sizeof(fp16));
                    qkPart                = xmx::dpas<8, 8, float, float, fp16, fp16>(qkPart, kData, qData5);
                    kData                 = slm_block_load<fp16, 256>(k_part_base + 12 * 128 * sizeof(fp16));
                    qkPart                = xmx::dpas<8, 8, float, float, fp16, fp16>(qkPart, kData, qData6);
                    kData                 = slm_block_load<fp16, 256>(k_part_base + 14 * 128 * sizeof(fp16));
                    qkPart                = xmx::dpas<8, 8, float, float, fp16, fp16>(qkPart, kData, qData7);

                    const uint32_t partial_index = ((q_group * 2 + key_half) * 4 + depth_part);
                    const uint32_t partial_base  = SLM_Q_PARTIAL + partial_index * 128 * sizeof(float);
                    slm_block_store<float, 128>(partial_base, qkPart);

                    barrier();

                    // -------- Reduce four hidden128 QK partials, one query row per lane. --------
                    const uint32_t soft_q_group = lane >> 3;
                    const uint32_t soft_q_row   = lane & 7;

                    simd<float, 16> qkLo = 0.0f;
                    simd<float, 16> qkHi = 0.0f;

                    qkLo += slm_block_load<float, 16>(SLM_Q_PARTIAL + (((soft_q_group * 2 + 0) * 4 + 0) * 128 + soft_q_row * 16) * sizeof(float));
                    qkLo += slm_block_load<float, 16>(SLM_Q_PARTIAL + (((soft_q_group * 2 + 0) * 4 + 1) * 128 + soft_q_row * 16) * sizeof(float));
                    qkLo += slm_block_load<float, 16>(SLM_Q_PARTIAL + (((soft_q_group * 2 + 0) * 4 + 2) * 128 + soft_q_row * 16) * sizeof(float));
                    qkLo += slm_block_load<float, 16>(SLM_Q_PARTIAL + (((soft_q_group * 2 + 0) * 4 + 3) * 128 + soft_q_row * 16) * sizeof(float));

                    qkHi += slm_block_load<float, 16>(SLM_Q_PARTIAL + (((soft_q_group * 2 + 1) * 4 + 0) * 128 + soft_q_row * 16) * sizeof(float));
                    qkHi += slm_block_load<float, 16>(SLM_Q_PARTIAL + (((soft_q_group * 2 + 1) * 4 + 1) * 128 + soft_q_row * 16) * sizeof(float));
                    qkHi += slm_block_load<float, 16>(SLM_Q_PARTIAL + (((soft_q_group * 2 + 1) * 4 + 2) * 128 + soft_q_row * 16) * sizeof(float));
                    qkHi += slm_block_load<float, 16>(SLM_Q_PARTIAL + (((soft_q_group * 2 + 1) * 4 + 3) * 128 + soft_q_row * 16) * sizeof(float));

                    const uint32_t soft_query_row = token_block + lane;
                    float          compensate     = 1.0f;

                    if (soft_query_row < token_len) {
                        qkLo *= attn_scale;
                        qkHi *= attn_scale;

                        uint32_t       mask_word      = 0;
                        const uint32_t mask_byte_base = kv_base >> 3;
                        const uint32_t mask_row_base  = soft_query_row * mask_row_bytes;

                        if (mask != nullptr && mask_info.type == GGML_TYPE_I8 && mask_byte_base + 4 <= mask_row_bytes) {
                            mask_word = *reinterpret_cast<const uint32_t *>(mask + mask_row_base + mask_byte_base);
                        } else if (mask != nullptr && mask_info.type == GGML_TYPE_I8) {
                            if (mask_byte_base + 0 < mask_row_bytes)
                                mask_word |= uint32_t(mask[mask_row_base + mask_byte_base + 0]) << 0;
                            if (mask_byte_base + 1 < mask_row_bytes)
                                mask_word |= uint32_t(mask[mask_row_base + mask_byte_base + 1]) << 8;
                            if (mask_byte_base + 2 < mask_row_bytes)
                                mask_word |= uint32_t(mask[mask_row_base + mask_byte_base + 2]) << 16;
                            if (mask_byte_base + 3 < mask_row_bytes)
                                mask_word |= uint32_t(mask[mask_row_base + mask_byte_base + 3]) << 24;
                        }

                        simd<uint32_t, 16> kIdxLo = base16 + kv_base;
                        simd<uint32_t, 16> kIdxHi = kIdxLo + 16;

                        auto maskLo = (kIdxLo >= kv_compute_end);
                        auto maskHi = (kIdxHi >= kv_compute_end);

                        auto extMaskLo = ((mask_word & shifter) != 0);
                        auto extMaskHi = (((mask_word >> 16) & shifter) != 0);
                        maskLo |= extMaskLo;
                        maskHi |= extMaskHi;
                        if (mask != nullptr && mask_info.type == GGML_TYPE_F16) {
                            maskLo |= ptl_mask::apply<16>(qkLo, mask, mask_info, soft_query_row, kv_base, kv_len, token_len) != 0;
                            maskHi |= ptl_mask::apply<16>(qkHi, mask, mask_info, soft_query_row, kv_base + 16, kv_len, token_len) != 0;
                        }

                        const uint32_t q_abs = start_pos + soft_query_row;

                        qkLo.merge(FP32_MIN, maskLo);
                        qkHi.merge(FP32_MIN, maskHi);

                        const float tile_max_lo = hmax<float, float, 16>(qkLo);
                        const float tile_max_hi = hmax<float, float, 16>(qkHi);
                        const float tile_max    = tile_max_lo > tile_max_hi ? tile_max_lo : tile_max_hi;
                        const float cur_max     = tile_max > prev_max ? tile_max : prev_max;

                        qkLo -= cur_max;
                        qkHi -= cur_max;
                        qkLo = sycl::ext::intel::esimd::pow<float, 16, float>(2.718f, qkLo);
                        qkHi = sycl::ext::intel::esimd::pow<float, 16, float>(2.718f, qkHi);

                        // Required for a fully masked boundary tile: FP32_MIN
                        // subtracts to zero if cur_max is also FP32_MIN.
                        qkLo.merge(0.0f, maskLo);
                        qkHi.merge(0.0f, maskHi);

                        const float tile_sum = sycl::ext::intel::esimd::detail::sum<float, float, 16>(qkLo) + sycl::ext::intel::esimd::detail::sum<float, float, 16>(qkHi);

                        compensate = running_sum == 0.0f ? 0.0f : sycl::ext::intel::esimd::exp(prev_max - cur_max);

                        running_sum = running_sum * compensate + tile_sum;
                        prev_max    = cur_max;
                    } else {
                        qkLo       = 0.0f;
                        qkHi       = 0.0f;
                        compensate = 1.0f;
                    }

                    slm_block_store<float, 1>(SLM_COMP + lane * sizeof(float), simd<float, 1>(compensate));
                    // Softmax S layout: [q_group][key_half][8 query rows][16 keys].
                    simd<fp16, 16> sLo = qkLo;
                    simd<fp16, 16> sHi = qkHi;
                    slm_block_store<fp16, 16>(SLM_S + ((soft_q_group * 2 + 0) * 128 + soft_q_row * 16) * sizeof(fp16), sLo);
                    slm_block_store<fp16, 16>(SLM_S + ((soft_q_group * 2 + 1) * 128 + soft_q_row * 16) * sizeof(fp16), sHi);

                    // No barrier here: after the QK-partial barrier, K staging is
                    // dead. Lanes may start overwriting SLM_K_V with V while other
                    // lanes finish row-softmax in the disjoint S/COMP regions. The
                    // barrier after V staging synchronizes V + S + COMP together.
                    // -------- Reuse K SLM for V, packed for DPAS-B. --------
                    //
                    // Each lane loads two KV rows. Pair-interleaving exactly
                    // follows the proven hidden128 V staging concept.
                    const uint32_t v_key0 = kv_base + lane * 2;
                    const uint32_t v_key1 = v_key0 + 1;

                    simd<fp16, 128> vRow0 = 0.0f;
                    simd<fp16, 128> vRow1 = 0.0f;
                    simd<fp16, 32>  vPair = 0.0f;

                    // V hidden chunk [0:128]
                    vRow0 = 0.0f;
                    vRow1 = 0.0f;
                    if (v_key0 < kv_len) {
                        const uint32_t      token_offset = v_key0 * cacheline_size_q80;
                        simd<int8_t, 128>   v_raw        = block_load<int8_t, 128>(reinterpret_cast<int8_t *>(vCache) + token_offset + kvh * HIDDEN);
                        const simd<fp16, 4> v_scale      = block_load<fp16, 4>(reinterpret_cast<fp16 *>(vCache + token_offset + kv_head * HIDDEN) + kvh * 16);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            vRow0.select<32, 1>(i * 32) = v_scale[i] * v_raw.select<32, 1>(i * 32);
                        }
                    }
                    if (v_key1 < kv_len) {
                        const uint32_t      token_offset = v_key1 * cacheline_size_q80;
                        simd<int8_t, 128>   v_raw        = block_load<int8_t, 128>(reinterpret_cast<int8_t *>(vCache) + token_offset + kvh * HIDDEN);
                        const simd<fp16, 4> v_scale      = block_load<fp16, 4>(reinterpret_cast<fp16 *>(vCache + token_offset + kv_head * HIDDEN) + kvh * 16);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            vRow1.select<32, 1>(i * 32) = v_scale[i] * v_raw.select<32, 1>(i * 32);
                        }
                    }
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(0);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(0);
                    slm_block_store<fp16, 32>(SLM_K_V + (0 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(16);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(16);
                    slm_block_store<fp16, 32>(SLM_K_V + (1 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(32);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(32);
                    slm_block_store<fp16, 32>(SLM_K_V + (2 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(48);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(48);
                    slm_block_store<fp16, 32>(SLM_K_V + (3 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(64);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(64);
                    slm_block_store<fp16, 32>(SLM_K_V + (4 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(80);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(80);
                    slm_block_store<fp16, 32>(SLM_K_V + (5 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(96);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(96);
                    slm_block_store<fp16, 32>(SLM_K_V + (6 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(112);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(112);
                    slm_block_store<fp16, 32>(SLM_K_V + (7 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    // V hidden chunk [128:256]
                    vRow0 = 0.0f;
                    vRow1 = 0.0f;
                    if (v_key0 < kv_len) {
                        const uint32_t      token_offset = v_key0 * cacheline_size_q80;
                        simd<int8_t, 128>   v_raw        = block_load<int8_t, 128>(reinterpret_cast<int8_t *>(vCache) + token_offset + kvh * HIDDEN + 128);
                        const simd<fp16, 4> v_scale      = block_load<fp16, 4>(reinterpret_cast<fp16 *>(vCache + token_offset + kv_head * HIDDEN) + kvh * 16 + 4);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            vRow0.select<32, 1>(i * 32) = v_scale[i] * v_raw.select<32, 1>(i * 32);
                        }
                    }
                    if (v_key1 < kv_len) {
                        const uint32_t      token_offset = v_key1 * cacheline_size_q80;
                        simd<int8_t, 128>   v_raw        = block_load<int8_t, 128>(reinterpret_cast<int8_t *>(vCache) + token_offset + kvh * HIDDEN + 128);
                        const simd<fp16, 4> v_scale      = block_load<fp16, 4>(reinterpret_cast<fp16 *>(vCache + token_offset + kv_head * HIDDEN) + kvh * 16 + 4);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            vRow1.select<32, 1>(i * 32) = v_scale[i] * v_raw.select<32, 1>(i * 32);
                        }
                    }
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(0);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(0);
                    slm_block_store<fp16, 32>(SLM_K_V + (8 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(16);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(16);
                    slm_block_store<fp16, 32>(SLM_K_V + (9 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(32);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(32);
                    slm_block_store<fp16, 32>(SLM_K_V + (10 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(48);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(48);
                    slm_block_store<fp16, 32>(SLM_K_V + (11 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(64);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(64);
                    slm_block_store<fp16, 32>(SLM_K_V + (12 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(80);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(80);
                    slm_block_store<fp16, 32>(SLM_K_V + (13 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(96);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(96);
                    slm_block_store<fp16, 32>(SLM_K_V + (14 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(112);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(112);
                    slm_block_store<fp16, 32>(SLM_K_V + (15 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    // V hidden chunk [256:384]
                    vRow0 = 0.0f;
                    vRow1 = 0.0f;
                    if (v_key0 < kv_len) {
                        const uint32_t      token_offset = v_key0 * cacheline_size_q80;
                        simd<int8_t, 128>   v_raw        = block_load<int8_t, 128>(reinterpret_cast<int8_t *>(vCache) + token_offset + kvh * HIDDEN + 256);
                        const simd<fp16, 4> v_scale      = block_load<fp16, 4>(reinterpret_cast<fp16 *>(vCache + token_offset + kv_head * HIDDEN) + kvh * 16 + 8);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            vRow0.select<32, 1>(i * 32) = v_scale[i] * v_raw.select<32, 1>(i * 32);
                        }
                    }
                    if (v_key1 < kv_len) {
                        const uint32_t      token_offset = v_key1 * cacheline_size_q80;
                        simd<int8_t, 128>   v_raw        = block_load<int8_t, 128>(reinterpret_cast<int8_t *>(vCache) + token_offset + kvh * HIDDEN + 256);
                        const simd<fp16, 4> v_scale      = block_load<fp16, 4>(reinterpret_cast<fp16 *>(vCache + token_offset + kv_head * HIDDEN) + kvh * 16 + 8);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            vRow1.select<32, 1>(i * 32) = v_scale[i] * v_raw.select<32, 1>(i * 32);
                        }
                    }
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(0);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(0);
                    slm_block_store<fp16, 32>(SLM_K_V + (16 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(16);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(16);
                    slm_block_store<fp16, 32>(SLM_K_V + (17 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(32);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(32);
                    slm_block_store<fp16, 32>(SLM_K_V + (18 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(48);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(48);
                    slm_block_store<fp16, 32>(SLM_K_V + (19 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(64);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(64);
                    slm_block_store<fp16, 32>(SLM_K_V + (20 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(80);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(80);
                    slm_block_store<fp16, 32>(SLM_K_V + (21 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(96);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(96);
                    slm_block_store<fp16, 32>(SLM_K_V + (22 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(112);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(112);
                    slm_block_store<fp16, 32>(SLM_K_V + (23 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    // V hidden chunk [384:512]
                    vRow0 = 0.0f;
                    vRow1 = 0.0f;
                    if (v_key0 < kv_len) {
                        const uint32_t      token_offset = v_key0 * cacheline_size_q80;
                        simd<int8_t, 128>   v_raw        = block_load<int8_t, 128>(reinterpret_cast<int8_t *>(vCache) + token_offset + kvh * HIDDEN + 384);
                        const simd<fp16, 4> v_scale      = block_load<fp16, 4>(reinterpret_cast<fp16 *>(vCache + token_offset + kv_head * HIDDEN) + kvh * 16 + 12);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            vRow0.select<32, 1>(i * 32) = v_scale[i] * v_raw.select<32, 1>(i * 32);
                        }
                    }
                    if (v_key1 < kv_len) {
                        const uint32_t      token_offset = v_key1 * cacheline_size_q80;
                        simd<int8_t, 128>   v_raw        = block_load<int8_t, 128>(reinterpret_cast<int8_t *>(vCache) + token_offset + kvh * HIDDEN + 384);
                        const simd<fp16, 4> v_scale      = block_load<fp16, 4>(reinterpret_cast<fp16 *>(vCache + token_offset + kv_head * HIDDEN) + kvh * 16 + 12);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            vRow1.select<32, 1>(i * 32) = v_scale[i] * v_raw.select<32, 1>(i * 32);
                        }
                    }
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(0);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(0);
                    slm_block_store<fp16, 32>(SLM_K_V + (24 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(16);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(16);
                    slm_block_store<fp16, 32>(SLM_K_V + (25 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(32);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(32);
                    slm_block_store<fp16, 32>(SLM_K_V + (26 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(48);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(48);
                    slm_block_store<fp16, 32>(SLM_K_V + (27 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(64);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(64);
                    slm_block_store<fp16, 32>(SLM_K_V + (28 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(80);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(80);
                    slm_block_store<fp16, 32>(SLM_K_V + (29 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(96);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(96);
                    slm_block_store<fp16, 32>(SLM_K_V + (30 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);
                    vPair                  = 0.0f;
                    vPair.select<16, 2>(0) = vRow0.select<16, 1>(112);
                    vPair.select<16, 2>(1) = vRow1.select<16, 1>(112);
                    slm_block_store<fp16, 32>(SLM_K_V + (31 * KV_TILE * 16 + lane * 32) * sizeof(fp16), vPair);

                    barrier();

                    // -------- SV: two K16 DPAS operations for each 8x16 output tile. --------
                    simd<fp16, 128> sDataLo     = slm_block_load<fp16, 128>(SLM_S + (sv_q_group * 2 + 0) * 128 * sizeof(fp16));
                    simd<fp16, 128> sDataHi     = slm_block_load<fp16, 128>(SLM_S + (sv_q_group * 2 + 1) * 128 * sizeof(fp16));
                    simd<float, 8>  compensates = slm_block_load<float, 8>(SLM_COMP + sv_q_group * 8 * sizeof(float));

                    // Rescale previous online-softmax accumulators row-by-row.
                    outAcc0.select<16, 1>(0) *= (float) compensates[0];
                    outAcc1.select<16, 1>(0) *= (float) compensates[0];
                    outAcc2.select<16, 1>(0) *= (float) compensates[0];
                    outAcc3.select<16, 1>(0) *= (float) compensates[0];
                    outAcc0.select<16, 1>(16) *= (float) compensates[1];
                    outAcc1.select<16, 1>(16) *= (float) compensates[1];
                    outAcc2.select<16, 1>(16) *= (float) compensates[1];
                    outAcc3.select<16, 1>(16) *= (float) compensates[1];
                    outAcc0.select<16, 1>(32) *= (float) compensates[2];
                    outAcc1.select<16, 1>(32) *= (float) compensates[2];
                    outAcc2.select<16, 1>(32) *= (float) compensates[2];
                    outAcc3.select<16, 1>(32) *= (float) compensates[2];
                    outAcc0.select<16, 1>(48) *= (float) compensates[3];
                    outAcc1.select<16, 1>(48) *= (float) compensates[3];
                    outAcc2.select<16, 1>(48) *= (float) compensates[3];
                    outAcc3.select<16, 1>(48) *= (float) compensates[3];
                    outAcc0.select<16, 1>(64) *= (float) compensates[4];
                    outAcc1.select<16, 1>(64) *= (float) compensates[4];
                    outAcc2.select<16, 1>(64) *= (float) compensates[4];
                    outAcc3.select<16, 1>(64) *= (float) compensates[4];
                    outAcc0.select<16, 1>(80) *= (float) compensates[5];
                    outAcc1.select<16, 1>(80) *= (float) compensates[5];
                    outAcc2.select<16, 1>(80) *= (float) compensates[5];
                    outAcc3.select<16, 1>(80) *= (float) compensates[5];
                    outAcc0.select<16, 1>(96) *= (float) compensates[6];
                    outAcc1.select<16, 1>(96) *= (float) compensates[6];
                    outAcc2.select<16, 1>(96) *= (float) compensates[6];
                    outAcc3.select<16, 1>(96) *= (float) compensates[6];
                    outAcc0.select<16, 1>(112) *= (float) compensates[7];
                    outAcc1.select<16, 1>(112) *= (float) compensates[7];
                    outAcc2.select<16, 1>(112) *= (float) compensates[7];
                    outAcc3.select<16, 1>(112) *= (float) compensates[7];

                    simd<fp16, 256> vData = slm_block_load<fp16, 256>(SLM_K_V + ((out_group_base + 0) * KV_TILE * 16 + 0 * 16 * 16) * sizeof(fp16));
                    outAcc0               = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc0, vData, sDataLo);
                    vData                 = slm_block_load<fp16, 256>(SLM_K_V + ((out_group_base + 0) * KV_TILE * 16 + 1 * 16 * 16) * sizeof(fp16));
                    outAcc0               = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc0, vData, sDataHi);

                    vData   = slm_block_load<fp16, 256>(SLM_K_V + ((out_group_base + 1) * KV_TILE * 16 + 0 * 16 * 16) * sizeof(fp16));
                    outAcc1 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc1, vData, sDataLo);
                    vData   = slm_block_load<fp16, 256>(SLM_K_V + ((out_group_base + 1) * KV_TILE * 16 + 1 * 16 * 16) * sizeof(fp16));
                    outAcc1 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc1, vData, sDataHi);

                    vData   = slm_block_load<fp16, 256>(SLM_K_V + ((out_group_base + 2) * KV_TILE * 16 + 0 * 16 * 16) * sizeof(fp16));
                    outAcc2 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc2, vData, sDataLo);
                    vData   = slm_block_load<fp16, 256>(SLM_K_V + ((out_group_base + 2) * KV_TILE * 16 + 1 * 16 * 16) * sizeof(fp16));
                    outAcc2 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc2, vData, sDataHi);

                    vData   = slm_block_load<fp16, 256>(SLM_K_V + ((out_group_base + 3) * KV_TILE * 16 + 0 * 16 * 16) * sizeof(fp16));
                    outAcc3 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc3, vData, sDataLo);
                    vData   = slm_block_load<fp16, 256>(SLM_K_V + ((out_group_base + 3) * KV_TILE * 16 + 1 * 16 * 16) * sizeof(fp16));
                    outAcc3 = xmx::dpas<8, 8, float, float, fp16, fp16>(outAcc3, vData, sDataHi);

                    // Protect V/S/partial reads from the next tile's K/partial stores.
                    barrier();
                }

                // running_sum is row-private GRF state across the entire KV loop.
                // Publish it only once; SV owners need it only for final normalize.
                slm_block_store<float, 1>(SLM_SUM + lane * sizeof(float), simd<float, 1>(running_sum));
                barrier();

                // -------- Normalize and write the 8x64 output tile owned by this lane. --------
                simd<float, 8> finalSums = slm_block_load<float, 8>(SLM_SUM + sv_q_group * 8 * sizeof(float));

                const uint32_t out_row_0 = token_block + sv_q_group * 8 + 0;
                if (out_row_0 < token_len) {
                    const float     denom_0    = finalSums[0];
                    simd<float, 16> outVec_0_0 = outAcc0.select<16, 1>(0);
                    if (denom_0 != 0.0f)
                        outVec_0_0 /= denom_0;
                    else
                        outVec_0_0 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_0 * q_head + qh) * HIDDEN + (out_group_base + 0) * 16, outVec_0_0);
                    simd<float, 16> outVec_0_1 = outAcc1.select<16, 1>(0);
                    if (denom_0 != 0.0f)
                        outVec_0_1 /= denom_0;
                    else
                        outVec_0_1 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_0 * q_head + qh) * HIDDEN + (out_group_base + 1) * 16, outVec_0_1);
                    simd<float, 16> outVec_0_2 = outAcc2.select<16, 1>(0);
                    if (denom_0 != 0.0f)
                        outVec_0_2 /= denom_0;
                    else
                        outVec_0_2 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_0 * q_head + qh) * HIDDEN + (out_group_base + 2) * 16, outVec_0_2);
                    simd<float, 16> outVec_0_3 = outAcc3.select<16, 1>(0);
                    if (denom_0 != 0.0f)
                        outVec_0_3 /= denom_0;
                    else
                        outVec_0_3 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_0 * q_head + qh) * HIDDEN + (out_group_base + 3) * 16, outVec_0_3);
                }
                const uint32_t out_row_1 = token_block + sv_q_group * 8 + 1;
                if (out_row_1 < token_len) {
                    const float     denom_1    = finalSums[1];
                    simd<float, 16> outVec_1_0 = outAcc0.select<16, 1>(16);
                    if (denom_1 != 0.0f)
                        outVec_1_0 /= denom_1;
                    else
                        outVec_1_0 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_1 * q_head + qh) * HIDDEN + (out_group_base + 0) * 16, outVec_1_0);
                    simd<float, 16> outVec_1_1 = outAcc1.select<16, 1>(16);
                    if (denom_1 != 0.0f)
                        outVec_1_1 /= denom_1;
                    else
                        outVec_1_1 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_1 * q_head + qh) * HIDDEN + (out_group_base + 1) * 16, outVec_1_1);
                    simd<float, 16> outVec_1_2 = outAcc2.select<16, 1>(16);
                    if (denom_1 != 0.0f)
                        outVec_1_2 /= denom_1;
                    else
                        outVec_1_2 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_1 * q_head + qh) * HIDDEN + (out_group_base + 2) * 16, outVec_1_2);
                    simd<float, 16> outVec_1_3 = outAcc3.select<16, 1>(16);
                    if (denom_1 != 0.0f)
                        outVec_1_3 /= denom_1;
                    else
                        outVec_1_3 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_1 * q_head + qh) * HIDDEN + (out_group_base + 3) * 16, outVec_1_3);
                }
                const uint32_t out_row_2 = token_block + sv_q_group * 8 + 2;
                if (out_row_2 < token_len) {
                    const float     denom_2    = finalSums[2];
                    simd<float, 16> outVec_2_0 = outAcc0.select<16, 1>(32);
                    if (denom_2 != 0.0f)
                        outVec_2_0 /= denom_2;
                    else
                        outVec_2_0 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_2 * q_head + qh) * HIDDEN + (out_group_base + 0) * 16, outVec_2_0);
                    simd<float, 16> outVec_2_1 = outAcc1.select<16, 1>(32);
                    if (denom_2 != 0.0f)
                        outVec_2_1 /= denom_2;
                    else
                        outVec_2_1 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_2 * q_head + qh) * HIDDEN + (out_group_base + 1) * 16, outVec_2_1);
                    simd<float, 16> outVec_2_2 = outAcc2.select<16, 1>(32);
                    if (denom_2 != 0.0f)
                        outVec_2_2 /= denom_2;
                    else
                        outVec_2_2 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_2 * q_head + qh) * HIDDEN + (out_group_base + 2) * 16, outVec_2_2);
                    simd<float, 16> outVec_2_3 = outAcc3.select<16, 1>(32);
                    if (denom_2 != 0.0f)
                        outVec_2_3 /= denom_2;
                    else
                        outVec_2_3 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_2 * q_head + qh) * HIDDEN + (out_group_base + 3) * 16, outVec_2_3);
                }
                const uint32_t out_row_3 = token_block + sv_q_group * 8 + 3;
                if (out_row_3 < token_len) {
                    const float     denom_3    = finalSums[3];
                    simd<float, 16> outVec_3_0 = outAcc0.select<16, 1>(48);
                    if (denom_3 != 0.0f)
                        outVec_3_0 /= denom_3;
                    else
                        outVec_3_0 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_3 * q_head + qh) * HIDDEN + (out_group_base + 0) * 16, outVec_3_0);
                    simd<float, 16> outVec_3_1 = outAcc1.select<16, 1>(48);
                    if (denom_3 != 0.0f)
                        outVec_3_1 /= denom_3;
                    else
                        outVec_3_1 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_3 * q_head + qh) * HIDDEN + (out_group_base + 1) * 16, outVec_3_1);
                    simd<float, 16> outVec_3_2 = outAcc2.select<16, 1>(48);
                    if (denom_3 != 0.0f)
                        outVec_3_2 /= denom_3;
                    else
                        outVec_3_2 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_3 * q_head + qh) * HIDDEN + (out_group_base + 2) * 16, outVec_3_2);
                    simd<float, 16> outVec_3_3 = outAcc3.select<16, 1>(48);
                    if (denom_3 != 0.0f)
                        outVec_3_3 /= denom_3;
                    else
                        outVec_3_3 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_3 * q_head + qh) * HIDDEN + (out_group_base + 3) * 16, outVec_3_3);
                }
                const uint32_t out_row_4 = token_block + sv_q_group * 8 + 4;
                if (out_row_4 < token_len) {
                    const float     denom_4    = finalSums[4];
                    simd<float, 16> outVec_4_0 = outAcc0.select<16, 1>(64);
                    if (denom_4 != 0.0f)
                        outVec_4_0 /= denom_4;
                    else
                        outVec_4_0 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_4 * q_head + qh) * HIDDEN + (out_group_base + 0) * 16, outVec_4_0);
                    simd<float, 16> outVec_4_1 = outAcc1.select<16, 1>(64);
                    if (denom_4 != 0.0f)
                        outVec_4_1 /= denom_4;
                    else
                        outVec_4_1 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_4 * q_head + qh) * HIDDEN + (out_group_base + 1) * 16, outVec_4_1);
                    simd<float, 16> outVec_4_2 = outAcc2.select<16, 1>(64);
                    if (denom_4 != 0.0f)
                        outVec_4_2 /= denom_4;
                    else
                        outVec_4_2 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_4 * q_head + qh) * HIDDEN + (out_group_base + 2) * 16, outVec_4_2);
                    simd<float, 16> outVec_4_3 = outAcc3.select<16, 1>(64);
                    if (denom_4 != 0.0f)
                        outVec_4_3 /= denom_4;
                    else
                        outVec_4_3 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_4 * q_head + qh) * HIDDEN + (out_group_base + 3) * 16, outVec_4_3);
                }
                const uint32_t out_row_5 = token_block + sv_q_group * 8 + 5;
                if (out_row_5 < token_len) {
                    const float     denom_5    = finalSums[5];
                    simd<float, 16> outVec_5_0 = outAcc0.select<16, 1>(80);
                    if (denom_5 != 0.0f)
                        outVec_5_0 /= denom_5;
                    else
                        outVec_5_0 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_5 * q_head + qh) * HIDDEN + (out_group_base + 0) * 16, outVec_5_0);
                    simd<float, 16> outVec_5_1 = outAcc1.select<16, 1>(80);
                    if (denom_5 != 0.0f)
                        outVec_5_1 /= denom_5;
                    else
                        outVec_5_1 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_5 * q_head + qh) * HIDDEN + (out_group_base + 1) * 16, outVec_5_1);
                    simd<float, 16> outVec_5_2 = outAcc2.select<16, 1>(80);
                    if (denom_5 != 0.0f)
                        outVec_5_2 /= denom_5;
                    else
                        outVec_5_2 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_5 * q_head + qh) * HIDDEN + (out_group_base + 2) * 16, outVec_5_2);
                    simd<float, 16> outVec_5_3 = outAcc3.select<16, 1>(80);
                    if (denom_5 != 0.0f)
                        outVec_5_3 /= denom_5;
                    else
                        outVec_5_3 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_5 * q_head + qh) * HIDDEN + (out_group_base + 3) * 16, outVec_5_3);
                }
                const uint32_t out_row_6 = token_block + sv_q_group * 8 + 6;
                if (out_row_6 < token_len) {
                    const float     denom_6    = finalSums[6];
                    simd<float, 16> outVec_6_0 = outAcc0.select<16, 1>(96);
                    if (denom_6 != 0.0f)
                        outVec_6_0 /= denom_6;
                    else
                        outVec_6_0 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_6 * q_head + qh) * HIDDEN + (out_group_base + 0) * 16, outVec_6_0);
                    simd<float, 16> outVec_6_1 = outAcc1.select<16, 1>(96);
                    if (denom_6 != 0.0f)
                        outVec_6_1 /= denom_6;
                    else
                        outVec_6_1 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_6 * q_head + qh) * HIDDEN + (out_group_base + 1) * 16, outVec_6_1);
                    simd<float, 16> outVec_6_2 = outAcc2.select<16, 1>(96);
                    if (denom_6 != 0.0f)
                        outVec_6_2 /= denom_6;
                    else
                        outVec_6_2 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_6 * q_head + qh) * HIDDEN + (out_group_base + 2) * 16, outVec_6_2);
                    simd<float, 16> outVec_6_3 = outAcc3.select<16, 1>(96);
                    if (denom_6 != 0.0f)
                        outVec_6_3 /= denom_6;
                    else
                        outVec_6_3 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_6 * q_head + qh) * HIDDEN + (out_group_base + 3) * 16, outVec_6_3);
                }
                const uint32_t out_row_7 = token_block + sv_q_group * 8 + 7;
                if (out_row_7 < token_len) {
                    const float     denom_7    = finalSums[7];
                    simd<float, 16> outVec_7_0 = outAcc0.select<16, 1>(112);
                    if (denom_7 != 0.0f)
                        outVec_7_0 /= denom_7;
                    else
                        outVec_7_0 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_7 * q_head + qh) * HIDDEN + (out_group_base + 0) * 16, outVec_7_0);
                    simd<float, 16> outVec_7_1 = outAcc1.select<16, 1>(112);
                    if (denom_7 != 0.0f)
                        outVec_7_1 /= denom_7;
                    else
                        outVec_7_1 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_7 * q_head + qh) * HIDDEN + (out_group_base + 1) * 16, outVec_7_1);
                    simd<float, 16> outVec_7_2 = outAcc2.select<16, 1>(112);
                    if (denom_7 != 0.0f)
                        outVec_7_2 /= denom_7;
                    else
                        outVec_7_2 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_7 * q_head + qh) * HIDDEN + (out_group_base + 2) * 16, outVec_7_2);
                    simd<float, 16> outVec_7_3 = outAcc3.select<16, 1>(112);
                    if (denom_7 != 0.0f)
                        outVec_7_3 /= denom_7;
                    else
                        outVec_7_3 = 0.0f;
                    block_store<float, 16>(reinterpret_cast<float *>(outputs) + (out_row_7 * q_head + qh) * HIDDEN + (out_group_base + 3) * 16, outVec_7_3);
                }
            });
        });
    } catch (const sycl::exception & e) {
        std::cout << "SYCL exception caught: " << e.what() << '\n';
        return false;
    }
    return true;
}

// MT: mask element type (float for fp32 mask, fp16 for fp16 mask)
template <typename IT, typename OT, int HEAD_DIM>
bool runGQA_vec_q80_hidden128_masked(void *     stream,
                                     const IT * query,
                                     uint8_t *  kcache_data,
                                     uint8_t *  vcache_data,
                                     uint8_t *  mask_data,
                                     OT *       outputs,
                                     uint32_t   token_len,
                                     uint32_t   kv_len,
                                     uint32_t   kv_head,
                                     uint32_t   q_head,
                                     float      attn_scale, ptl_gqa_mask mask_info) {
    static_assert(HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256, "HEAD_DIM must be 64/128/256");
    constexpr uint32_t BLOCKS = HEAD_DIM / 32;

    const uint32_t    localThread = 32;
    sycl::range<2>    GlobalRange(localThread * q_head, token_len);
    sycl::range<2>    LocalRange(localThread, 1);
    sycl::nd_range<2> Range(GlobalRange, LocalRange);
    sycl::queue *     q = (sycl::queue *) stream;

    uint32_t cacheline_size = kv_head * HEAD_DIM / 32 * 34;

    q->submit([&](handler & cgh) {
        cgh.parallel_for(Range, [=](nd_item<2> ndi) SYCL_ESIMD_KERNEL {
            slm_init(localThread * HEAD_DIM * sizeof(float) + localThread * sizeof(float) + localThread * sizeof(float));
            const uint32_t slmOffset_qkvResult  = 0;
            const uint32_t slmOffset_softmaxSum = localThread * HEAD_DIM * sizeof(float);
            const uint32_t slmOffset_maxqk      = localThread * HEAD_DIM * sizeof(float) + localThread * sizeof(float);

            int h             = ndi.get_group(0);
            int t             = ndi.get_group(1);
            int localLinearId = ndi.get_local_linear_id();
            int hk            = h * kv_head / q_head;

            int loopStep = 8 * localThread;
            int loopNum  = (kv_len + loopStep - 1) / loopStep;

            float                 maxQK      = FP32_MIN;
            float                 accSoftMax = 0.0;
            simd<float, HEAD_DIM> accResult  = 0.0;

            simd<fp16, HEAD_DIM> qData = block_load<IT, HEAD_DIM>(query + h * HEAD_DIM + t * q_head * HEAD_DIM);

            for (int l = 0; l < loopNum; l++) {
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    uint32_t token_idx = l * loopStep + localLinearId * 8 + j;
                    if (token_idx >= kv_len) {
                        break;
                    }
                    const float mask_val = ptl_mask::at(mask_data, mask_info, t, token_idx, kv_len);
                    if (mask_val == ptl_mask::negative_infinity) {
                        continue;
                    }

                    uint32_t               token_offset = token_idx * cacheline_size;
                    simd<int8_t, HEAD_DIM> kRaw         = block_load<int8_t, HEAD_DIM>((int8_t *) kcache_data + token_offset + hk * HEAD_DIM);
                    simd<int8_t, HEAD_DIM> vRaw         = block_load<int8_t, HEAD_DIM>((int8_t *) vcache_data + token_offset + hk * HEAD_DIM);

                    simd<float, HEAD_DIM> kData;
                    simd<float, HEAD_DIM> vData;
#pragma unroll
                    for (int b = 0; b < BLOCKS; b++) {
                        uint32_t scale_off                   = token_offset + kv_head * HEAD_DIM + (hk * BLOCKS + b) * sizeof(fp16);
                        float    kscale                      = (float) (*(fp16 *) ((uint8_t *) kcache_data + scale_off));
                        float    vscale                      = (float) (*(fp16 *) ((uint8_t *) vcache_data + scale_off));
                        kData.template select<32, 1>(b * 32) = kscale * kRaw.template select<32, 1>(b * 32);
                        vData.template select<32, 1>(b * 32) = vscale * vRaw.template select<32, 1>(b * 32);
                    }

                    simd<float, HEAD_DIM> temp             = qData * kData;
                    float qkResult = sycl::ext::intel::esimd::detail::sum<float, float, HEAD_DIM>(temp) * attn_scale + mask_val;
                    if (qkResult > maxQK) {
                        float compensate = sycl::ext::intel::esimd::exp(maxQK - qkResult);
                        accResult        = accResult * compensate + vData;
                        accSoftMax       = accSoftMax * compensate + 1.0;
                        maxQK            = qkResult;
                    } else {
                        float compensate = sycl::ext::intel::esimd::exp(qkResult - maxQK);
                        accResult        = accResult + compensate * vData;
                        accSoftMax       = accSoftMax + compensate;
                    }
                }
            }

            slm_block_store<float, 1>(slmOffset_maxqk + localLinearId * sizeof(float), maxQK);

            barrier();

            simd<float, localThread> maxQKs      = slm_block_load<float, localThread>(slmOffset_maxqk);
            float                    globalMaxQK = hmax<float, float, localThread>(maxQKs);
            float                    compensate  = sycl::ext::intel::esimd::exp(maxQK - globalMaxQK);
            accResult                            = accResult * compensate;
            accSoftMax                           = accSoftMax * compensate;
            slm_block_store<float, HEAD_DIM>(slmOffset_qkvResult + localLinearId * HEAD_DIM * sizeof(float), accResult);
            slm_block_store<float, 1>(slmOffset_softmaxSum + localLinearId * sizeof(float), accSoftMax);

            barrier();

            constexpr uint32_t accBlock = localThread / 4;
            if (localLinearId < 4) {
                accResult  = 0.0;
                accSoftMax = 0.0;
#pragma unroll
                for (int i = 0; i < accBlock; i++) {
                    accResult  = accResult + slm_block_load<float, HEAD_DIM>(slmOffset_qkvResult + (localLinearId * accBlock + i) * HEAD_DIM * sizeof(float));
                    accSoftMax = accSoftMax + slm_block_load<float, 1>(slmOffset_softmaxSum + (localLinearId * accBlock + i) * sizeof(float));
                }

                slm_block_store<float, HEAD_DIM>(slmOffset_qkvResult + localLinearId * accBlock * HEAD_DIM * sizeof(float), accResult);
                slm_block_store<float, 1>(slmOffset_softmaxSum + localLinearId * accBlock * sizeof(float), accSoftMax);
            }

            barrier();

            if (localLinearId == 0) {
                accResult  = 0.0;
                accSoftMax = 0.0;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    accResult  = accResult + slm_block_load<float, HEAD_DIM>(slmOffset_qkvResult + i * accBlock * HEAD_DIM * sizeof(float));
                    accSoftMax = accSoftMax + slm_block_load<float, 1>(slmOffset_softmaxSum + i * accBlock * sizeof(float));
                }

                if (accSoftMax > 0) {
                    accResult = accResult / accSoftMax;
                } else {
                    accResult = 0.0;
                }
                block_store<OT, HEAD_DIM>((OT *) outputs + h * HEAD_DIM + t * q_head * HEAD_DIM, accResult);
            }
        });
    });
    return true;
}

bool runGQA_vec_q80_masked(void * stream, const void * query, uint8_t * kCache, uint8_t * vCache, uint8_t * mask, void * outputs, uint32_t token_len, uint32_t kv_len, uint32_t kv_head, uint32_t q_head, uint32_t head_dim, float attn_scale, ptl_gqa_mask mask_info) {
    switch (head_dim) {
        case 128:
            return runGQA_vec_q80_hidden128_masked<float, float, 128>(stream, (float *) query, kCache, vCache, mask, (float *) outputs, token_len, kv_len, kv_head, q_head, attn_scale, mask_info);
        case 256:
            return false;
        case 512:
            return false;
        default:
            return false;
    }

    return false;
}

bool runGQA_mat_q80_masked_xmx(sycl::queue * q,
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
            return runGQA_mat_q80_hidden128_masked_xmx_simd16<float, float>(q, query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale, mask_info);
        case 256:
            return runGQA_mat_q80_hidden256_masked_xmx_simd16(q, query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale, mask_info);
        case 512:
            return runGQA_mat_q80_hidden512_masked_xmx_simd16(q, query, kCache, vCache, mask, outputs, token_len, kv_len, kv_head, q_head, attn_scale, mask_info);
        default:
            return false;
    }

    return false;
}
