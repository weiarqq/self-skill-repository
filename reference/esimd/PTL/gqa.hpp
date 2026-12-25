#pragma once

#include "../../common.hpp"

#include <sycl/sycl.hpp>

struct ptl_gqa_mask {
    ggml_type type   = GGML_TYPE_I8;
    size_t    stride = 0;
};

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
                           float         attn_scale, ptl_gqa_mask mask_info = {});
bool runGQA_vec_masked(sycl::queue * q, uint8_t * query, uint8_t * kCache, uint8_t * vCache, uint8_t * mask, uint8_t * outputs, uint32_t token_len, uint32_t kv_len, uint32_t kv_head, uint32_t q_head, uint32_t head_dim, float attn_scale, ptl_gqa_mask mask_info = {});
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
                               float         attn_scale, ptl_gqa_mask mask_info = {});
bool runGQA_vec_q80_masked(void * stream, const void * query, uint8_t * kCache, uint8_t * vCache, uint8_t * mask, void * outputs, uint32_t token_len, uint32_t kv_len, uint32_t kv_head, uint32_t q_head, uint32_t head_dim, float attn_scale, ptl_gqa_mask mask_info = {});

namespace ptl {

bool supports_gqa(gpu_arch arch, const ggml_tensor * query, const ggml_tensor * key, const ggml_tensor * value, const ggml_tensor * mask, const ggml_tensor * output);

bool gqa(ggml_backend_sycl_context & ctx, const ggml_tensor * query, const ggml_tensor * key, const ggml_tensor * value, const ggml_tensor * mask, ggml_tensor * output, float scale);

}  // namespace ptl
