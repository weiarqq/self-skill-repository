#pragma once

#include "../common.hpp"

namespace sycl_esimd {

bool supports_gemm(const sycl_device_info & device, ggml_type type);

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

bool gemv_id(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const dpct::queue_ptr & stream);

}  // namespace sycl_esimd
