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

#include "ggml-shuffle.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <vector>

using namespace sycl;
using fp16 = sycl::half;
namespace sycl_shuffle {
    
static inline size_t checked_num_blocks(uint32_t input_len, uint32_t output_len, uint32_t block_size) {
    GGML_ASSERT(block_size != 0);
    GGML_ASSERT(input_len % block_size == 0);
    const size_t blocks_per_row = input_len / block_size;
    return static_cast<size_t>(output_len) * blocks_per_row;
}

void shuffle_q40_weights(const uint8_t * input, uint8_t * output, uint32_t input_len, uint32_t output_len) {
    typedef struct {
        sycl::half d;            // delta
        uint8_t    qs[128 / 2];  // nibbles / quants
    } block_q4_0;

    block_q4_0 * t = (block_q4_0 *) input;
    char *       p = (char *) output;
    sycl::half * h = (sycl::half *) (p + input_len * output_len / 2);

    for (int i = 0; i < input_len * output_len / 128; i++) {
        //memcpy(p, t[i].qs, QK4_0 / 2);
        for (int j = 0; j < 128 / 2; j += 16) {
            int8_t shuffle[32];
            for (int k = 0; k < 16; k++) {
                uint8_t hi      = t[i].qs[j + k] >> 4;
                uint8_t lo      = t[i].qs[j + k] & 0x0f;
                shuffle[k]      = lo - 8;  // 减去8 零点偏移
                shuffle[k + 16] = hi - 8;
            }
            // 高4位连续拼接 低4位连续拼接
            for (int k = 0; k < 16; k++) {
                p[j + k] = ((shuffle[2 * k + 1] & 0x0f) << 4) | (shuffle[2 * k] & 0x0f);
            }
        }

        p += (128 / 2);

        int vv                  = i / (input_len / 128);  // 当前第i个block属于第几行
        int hh                  = i % (input_len / 128);  // 当前第i个block属于第几列
        h[hh * output_len + vv] = t[i].d;                 // 转置 为按照output_len为一行， t.d原始维度为(input_len/128, output_len)
    }
}

void shuffle_q41_weights(const uint8_t * input, uint8_t * output, uint32_t input_len, uint32_t output_len) {
    typedef struct {
        union {
            struct {
                sycl::half d;  // delta
                sycl::half m;  // min
            };

            uint32_t dm;
        };

        uint8_t qs[32 / 2];  // nibbles / quants for 32 elements
    } block_q4_1_32;

    block_q4_1_32 * t = (block_q4_1_32 *) input;
    uint8_t *       p = (uint8_t *) output;
    sycl::half *    h = (sycl::half *) (p + input_len * output_len / 2);
    sycl::half *    z = (sycl::half *) (p + input_len * output_len / 2 + input_len * output_len / 32 * sizeof(sycl::half));

    for (int i = 0; i < input_len * output_len / 32; i++) {
        memcpy(p, t[i].qs, 32 / 2);
        p += (32 / 2);
    }

    // 按照 output_len 方向，走32步，每次一个元素
    uint32_t idx = 0;
    for (int j = 0; j < output_len / 32; j++) {
        for (int k = 0; k < input_len / 32; k++) {
            for (int i = 0; i < 32; i++) {
                h[idx] = t[(j * 32 + i) * (input_len / 32) + k].d;
                z[idx] = t[(j * 32 + i) * (input_len / 32) + k].m;
                ++idx;
            }
        }
    }
}

void shuffle_q4_k_weights(const uint8_t * input, uint8_t * output, uint32_t input_len, uint32_t output_len) {
    const size_t blocks_per_row = input_len / QK_K;
    const size_t block_count    = checked_num_blocks(input_len, output_len, QK_K);
    const auto * blocks         = reinterpret_cast<const block_q4_K *>(input);
    uint8_t *    packed         = output;
    uint8_t *    scales         = packed + block_count * sizeof(block_q4_K::qs);
    auto *       d              = reinterpret_cast<ggml_half *>(scales + block_count * K_SCALE_SIZE);
    ggml_half *  dmin           = d + block_count;

    for (size_t block = 0; block < block_count; ++block) {
        for (size_t group = 0; group < QK_K / 32; ++group) {
            const uint8_t * source = blocks[block].qs + group / 2 * 32;
            uint8_t *       target = packed + block * sizeof(block_q4_K::qs) + group * 16;
            const uint32_t  shift  = group % 2 * 4;
            for (size_t k = 0; k < 16; ++k) {
                target[k] = ((source[k] >> shift) & 0x0f) | (((source[k + 16] >> shift) & 0x0f) << 4);
            }
        }
    }

    for (size_t output_group = 0; output_group < output_len / 32; ++output_group) {
        for (size_t block = 0; block < blocks_per_row; ++block) {
            for (size_t row = 0; row < 32; ++row) {
                const size_t source = (output_group * 32 + row) * blocks_per_row + block;
                const size_t target = (output_group * blocks_per_row + block) * 32 + row;
                for (size_t byte = 0; byte < K_SCALE_SIZE; ++byte) {
                    scales[((output_group * blocks_per_row + block) * K_SCALE_SIZE + byte) * 32 + row] = blocks[source].scales[byte];
                }
                d[target]    = blocks[source].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
                dmin[target] = blocks[source].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
            }
        }
    }
}

void shuffle_q5_k_weights(const uint8_t * input, uint8_t * output, uint32_t input_len, uint32_t output_len) {
    static_assert(QK_K == 256 && K_SCALE_SIZE == 12, "This path requires 256-element Q5_K");
    static_assert(sizeof(block_q5_K) == 176, "Unexpected block_q5_K layout");
    GGML_ASSERT(input_len > 0 && input_len % QK_K == 0);
    GGML_ASSERT(output_len > 0 && output_len % 32 == 0);
    GGML_ASSERT(input != nullptr && output != nullptr && input != output);

    const size_t blocks_per_row = input_len / QK_K;
    const size_t block_count    = checked_num_blocks(input_len, output_len, QK_K);
    const auto * blocks         = reinterpret_cast<const block_q5_K *>(input);
    uint8_t *    low            = output;
    uint8_t *    high           = low + block_count * sizeof(block_q5_K::qs);
    uint8_t *    scales         = high + block_count * sizeof(block_q5_K::qh);
    auto *       d              = reinterpret_cast<ggml_half *>(scales + block_count * K_SCALE_SIZE);
    ggml_half *  dmin           = d + block_count;

    for (size_t row = 0; row < output_len; ++row) {
        for (size_t block = 0; block < blocks_per_row; ++block) {
            const size_t source         = row * blocks_per_row + block;
            const size_t metadata_block = (row / 32) * blocks_per_row + block;
            const size_t metadata_row   = row % 32;
            for (size_t group = 0; group < QK_K / 32; ++group) {
                const uint8_t * packed_source = blocks[source].qs + (group / 2) * 32;
                uint8_t *       packed_target = low + source * sizeof(block_q5_K::qs) + group * 16;
                const uint32_t  shift         = static_cast<uint32_t>(group % 2) * 4;
                for (size_t k = 0; k < 16; ++k) {
                    packed_target[k] = ((packed_source[k] >> shift) & 0x0f) | (((packed_source[k + 16] >> shift) & 0x0f) << 4);
                }

                // The ONLY change to the on-disk-sized planes is the qh bit order.
                for (size_t half = 0; half < 2; ++half) {
                    uint8_t even = 0;
                    uint8_t odd  = 0;
                    for (size_t pair = 0; pair < 8; ++pair) {
                        const size_t k = half * 16 + pair * 2;
                        even |= static_cast<uint8_t>(((blocks[source].qh[k] >> group) & 1u) << pair);
                        odd |= static_cast<uint8_t>(((blocks[source].qh[k + 1] >> group) & 1u) << pair);
                    }
                    const size_t index = (((metadata_block * 8 + group) * 2 + half) * 32 + metadata_row) * 2;
                    high[index]        = even;
                    high[index + 1]    = odd;
                }
            }
            for (size_t byte = 0; byte < K_SCALE_SIZE; ++byte) {
                scales[(metadata_block * K_SCALE_SIZE + byte) * 32 + metadata_row] = blocks[source].scales[byte];
            }
            const size_t metadata_index = metadata_block * 32 + metadata_row;
            d[metadata_index]           = blocks[source].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
            dmin[metadata_index]        = blocks[source].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
        }
    }
}

void shuffle_q6_k_weights(const uint8_t * input, uint8_t * output, uint32_t input_len, uint32_t output_len) {
    static_assert(QK_K == 256, "This path requires 256-element Q6_K");
    static_assert(sizeof(block_q6_K) == 210, "Unexpected block_q6_K layout");
    GGML_ASSERT(input_len > 0 && input_len % QK_K == 0);
    GGML_ASSERT(output_len > 0 && output_len % 32 == 0);
    GGML_ASSERT(input != nullptr && output != nullptr && input != output);

    const size_t blocks_per_row = input_len / QK_K;
    const size_t block_count    = checked_num_blocks(input_len, output_len, QK_K);
    const auto * blocks         = reinterpret_cast<const block_q6_K *>(input);
    uint8_t *    low            = output;
    uint8_t *    high           = low + block_count * sizeof(block_q6_K::ql);
    auto *       scales         = reinterpret_cast<int8_t *>(high + block_count * sizeof(block_q6_K::qh));
    auto *       d              = reinterpret_cast<ggml_half *>(scales + block_count * sizeof(block_q6_K::scales));

    for (size_t row = 0; row < output_len; ++row) {
        for (size_t block = 0; block < blocks_per_row; ++block) {
            const size_t source         = row * blocks_per_row + block;
            const size_t metadata_block = (row / 32) * blocks_per_row + block;
            const size_t metadata_row   = row % 32;
            for (size_t group = 0; group < 8; ++group) {
                // Q6_K ql packs K and K+64 in each original 128-weight half.
                // This is NOT the Q5_K qs mapping.
                const uint8_t * packed_source = blocks[source].ql + (group / 4) * 64 + (group % 2) * 32;
                uint8_t *       packed_target = low + source * 128 + group * 16;
                const uint32_t  shift         = static_cast<uint32_t>((group / 2) % 2) * 4;
                for (size_t k = 0; k < 16; ++k) {
                    packed_target[k] = ((packed_source[k] >> shift) & 0x0f) | (((packed_source[k + 16] >> shift) & 0x0f) << 4);
                }

                const uint8_t * high_source = blocks[source].qh + (group / 4) * 32;
                const uint32_t  high_shift  = static_cast<uint32_t>(group % 4) * 2;
                for (size_t half = 0; half < 2; ++half) {
                    for (size_t quarter = 0; quarter < 2; ++quarter) {
                        uint8_t even = 0;
                        uint8_t odd  = 0;
                        for (size_t pair = 0; pair < 4; ++pair) {
                            const size_t  k  = half * 16 + quarter * 8 + pair * 2;
                            const uint8_t h0 = ((high_source[k] >> high_shift) & 3u) ^ 2u;
                            const uint8_t h1 = ((high_source[k + 1] >> high_shift) & 3u) ^ 2u;
                            even |= static_cast<uint8_t>(h0 << (2 * pair));
                            odd |= static_cast<uint8_t>(h1 << (2 * pair));
                        }
                        const size_t index = (((((metadata_block * 8 + group) * 2 + half) * 2 + quarter) * 32) + metadata_row) * 2;
                        high[index]        = even;
                        high[index + 1]    = odd;
                    }
                }
            }
            for (size_t group16 = 0; group16 < 16; ++group16) {
                scales[(metadata_block * 16 + group16) * 32 + metadata_row] = blocks[source].scales[group16];
            }
            d[metadata_block * 32 + metadata_row] = blocks[source].d;
        }
    }
}

void shuffle_q51_weights(const uint8_t * input, uint8_t * output, uint32_t input_len, uint32_t output_len) {
    static_assert(sizeof(block_q5_1) == 24, "Unexpected Q5_1 layout");
    GGML_ASSERT(input && output && input != output && input_len > 0 && input_len % 32 == 0 && output_len > 0 && output_len % 16 == 0);
    // QS pairs and QH even/odd bits follow the N16 DPAS fragment order.
    const size_t blocks_per_row = input_len / 32;
    const size_t block_count    = checked_num_blocks(input_len, output_len, 32);
    const auto * blocks         = reinterpret_cast<const block_q5_1 *>(input);
    uint8_t *    low            = output;
    uint8_t *    high           = low + block_count * 16;
    auto *       d              = reinterpret_cast<ggml_half *>(high + block_count * 4);
    ggml_half *  m              = d + block_count;
    for (size_t row = 0; row < output_len; row += 16) {
        for (size_t k = 0; k < blocks_per_row; ++k) {
            const size_t tile = row / 16 * blocks_per_row + k;
            for (size_t n = 0; n < 16; ++n) {
                const block_q5_1 & block = blocks[(row + n) * blocks_per_row + k];
                d[tile * 16 + n]         = block.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
                m[tile * 16 + n]         = block.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.m;
                uint32_t high_bits;
                std::memcpy(&high_bits, block.qh, 4);
                for (size_t half = 0; half < 2; ++half) {
                    uint8_t even = 0, odd = 0;
                    for (size_t pair = 0; pair < 8; ++pair) {
                        even |= ((high_bits >> (half * 16 + pair * 2)) & 1u) << pair;
                        odd |= ((high_bits >> (half * 16 + pair * 2 + 1)) & 1u) << pair;
                    }
                    high[tile * 64 + half * 32 + n * 2]     = even;
                    high[tile * 64 + half * 32 + n * 2 + 1] = odd;
                }
                for (size_t j = 0; j < 16; ++j) {
                    low[tile * 256 + (j / 2) * 32 + n * 2 + j % 2] = block.qs[j];
                }
            }
        }
    }
}

void unshuffle_q51_weights(const uint8_t * input, uint8_t * output, uint32_t input_len, uint32_t output_len) {
    GGML_ASSERT(input && output && input != output && input_len > 0 && input_len % 32 == 0 && output_len > 0 && output_len % 16 == 0);
    const size_t      blocks_per_row = input_len / 32;
    const size_t      block_count    = checked_num_blocks(input_len, output_len, 32);
    auto *            blocks         = reinterpret_cast<block_q5_1 *>(output);
    const uint8_t *   high           = input + block_count * 16;
    const auto *      d              = reinterpret_cast<const ggml_half *>(high + block_count * 4);
    const ggml_half * m              = d + block_count;
    for (size_t row = 0; row < output_len; ++row) {
        for (size_t k = 0; k < blocks_per_row; ++k) {
            const size_t tile                             = row / 16 * blocks_per_row + k;
            const size_t lane                             = row % 16;
            block_q5_1 & block                            = blocks[row * blocks_per_row + k];
            block.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d = d[tile * 16 + lane];
            block.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.m = m[tile * 16 + lane];
            uint32_t high_bits                            = 0;
            for (size_t half = 0; half < 2; ++half) {
                const uint8_t even = high[tile * 64 + half * 32 + lane * 2];
                const uint8_t odd  = high[tile * 64 + half * 32 + lane * 2 + 1];
                for (size_t pair = 0; pair < 8; ++pair) {
                    high_bits |= ((even >> pair) & 1u) << (half * 16 + pair * 2);
                    high_bits |= ((odd >> pair) & 1u) << (half * 16 + pair * 2 + 1);
                }
            }
            std::memcpy(block.qh, &high_bits, 4);
            for (size_t j = 0; j < 16; ++j) {
                block.qs[j] = input[tile * 256 + (j / 2) * 32 + lane * 2 + j % 2];
            }
        }
    }
}

void shuffle_q80_weights(const uint8_t * input, uint8_t * output, uint32_t input_len, uint32_t output_len) {
    const auto * blocks         = reinterpret_cast<const block_q8_0 *>(input);
    auto *       packed         = reinterpret_cast<int8_t *>(output);
    auto *       scales         = reinterpret_cast<ggml_half *>(output + size_t(input_len) * output_len);
    const size_t blocks_per_row = input_len / 32;
    // [N16][K32][K-pair][N-lane][2] is the FP16 DPAS source-1 layout.
    for (size_t row = 0; row < output_len; row += 16) {
        for (size_t k = 0; k < blocks_per_row; ++k) {
            const size_t tile = row / 16 * blocks_per_row + k;
            for (size_t n = 0; n < 16; ++n) {
                const block_q8_0 & block = blocks[(row + n) * blocks_per_row + k];
                scales[tile * 16 + n]    = block.d;
                for (size_t pair = 0; pair < 16; ++pair) {
                    packed[tile * 512 + pair * 32 + n * 2]     = block.qs[pair * 2];
                    packed[tile * 512 + pair * 32 + n * 2 + 1] = block.qs[pair * 2 + 1];
                }
            }
        }
    }
}

bool shuffle_weights_soa(enum ggml_type input_type, const uint8_t * input, uint8_t * output, uint32_t input_len, uint32_t output_len, int64_t matrix_count) {
    using shuffle_fn   = void (*)(const uint8_t *, uint8_t *, uint32_t, uint32_t);
    shuffle_fn shuffle = nullptr;
    switch (input_type) {
        case GGML_TYPE_Q4_0:
            shuffle = shuffle_q40_weights;
            break;
        case GGML_TYPE_Q4_1:
            shuffle = shuffle_q41_weights;
            break;
        case GGML_TYPE_Q5_1:
            if (input_len == 0 || input_len % 32 || output_len == 0 || output_len % 32) {
                return false;
            }
            shuffle = shuffle_q51_weights;
            break;
        case GGML_TYPE_Q4_K:
            shuffle = shuffle_q4_k_weights;
            break;
        case GGML_TYPE_Q5_K:
            shuffle = shuffle_q5_k_weights;
            break;
        case GGML_TYPE_Q6_K:
            shuffle = shuffle_q6_k_weights;
            break;
        case GGML_TYPE_Q8_0:
            shuffle = shuffle_q80_weights;
            break;
        case GGML_TYPE_Q8_1:
            return false;
        default:
            return false;
            // GGML_ABORT("%s: unsupported input type: %s", __func__, ggml_type_name(input_type));
    }

    const size_t matrix_bytes = ggml_row_size(input_type, input_len) * output_len;
    for (int64_t matrix = 0; matrix < matrix_count; ++matrix) {
        shuffle(input + matrix * matrix_bytes, output + matrix * matrix_bytes, input_len, output_len);
    }
    return true;
}

bool shuffle_weights_soa(const ggml_tensor * tensor, const void * input, void * output) {
    if(!(tensor->ne[0] % 32 == 0 && tensor->ne[1] % 32 == 0)){
        return false;
    }
    if(QK_K != 256 ){
        return false;
    }
    if (!ggml_is_contiguous(tensor) || tensor->ne[3] != 1) {
        return false;
    }
    return shuffle_weights_soa(tensor->type, static_cast<const uint8_t *>(input), static_cast<uint8_t *>(output), static_cast<uint32_t>(tensor->ne[0]), static_cast<uint32_t>(tensor->ne[1]), tensor->ne[2] * tensor->ne[3]);
}

}  // namespace sycl_shuffle
