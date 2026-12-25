#pragma once

#include "../../common.hpp"

namespace ptl {

inline bool supports_gemm(gpu_arch arch, ggml_type type) {
    if (arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u) {
        return false;
    }

    return type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0;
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
          const dpct::queue_ptr &     stream);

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
              const dpct::queue_ptr & stream);

bool gemv_id_q51(ggml_backend_sycl_context & ctx, const ggml_tensor * weights, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output);

void gemm_id_q51(ggml_backend_sycl_context & ctx, const ggml_tensor * weights, const sycl::half * input, const int32_t * routes, const int32_t * experts, ggml_tensor * output, uint32_t tiles);

bool supports_gemv_id_swiglu_q4k(ggml_backend_sycl_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                                 const ggml_tensor * input, const ggml_tensor * ids, const ggml_tensor * output);
bool gemv_id_swiglu_q4k(ggml_backend_sycl_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                        const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output);

bool supports_gemv_id_reduce_q5k(ggml_backend_sycl_context & ctx, const ggml_tensor * weights, const ggml_tensor * input,
                                 const ggml_tensor * ids, const ggml_tensor * route_weights, const ggml_tensor * output, bool check_data = true);
bool gemv_id_reduce_q5k(ggml_backend_sycl_context & ctx, const ggml_tensor * weights, const ggml_tensor * input,
                        const ggml_tensor * ids, const ggml_tensor * route_weights, ggml_tensor * output);

bool supports_gemv_swiglu_q80(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                              const ggml_tensor * input, const ggml_tensor * output);
bool gemv_swiglu_q80(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                     const ggml_tensor * input, ggml_tensor * output);

}  // namespace ptl
