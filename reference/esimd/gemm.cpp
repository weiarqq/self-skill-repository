#include "gemm.hpp"

#include "ARL_S/qk-gemm.hpp"
#include "PTL/qk-gemm.hpp"

namespace sycl_esimd {

bool supports_gemm(const sycl_device_info & device, ggml_type type) {
    const bool supports_arl_s = arl_s::supports_gemm(device.hw_info.arch, type);
    const bool supports_ptl   = ptl::supports_gemm(device.hw_info.arch, type);
    GGML_SYCL_DEBUG("ESIMD GEMM route: arch=%s type=%s route=%s\n", device.hw_info.arch_name, ggml_type_name(type), supports_arl_s ? "ARL-S" : supports_ptl ? "PTL" : "fallback");
    return supports_arl_s || supports_ptl;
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
    const gpu_arch arch = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    if (arl_s::supports_gemm(arch, src0->type)) {
        arl_s::gemm(ctx, src0, src1, dst, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i, row_low, row_high, src1_ncols, src1_padded_col_size, stream);
        return;
    }
    if (ptl::supports_gemm(arch, src0->type)) {
        ptl::gemm(ctx, src0, src1, dst, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i, row_low, row_high, src1_ncols, src1_padded_col_size, stream);
        return;
    }

    GGML_ABORT("unsupported ESIMD GEMM architecture: %s", ggml_sycl_info().devices[ctx.device].hw_info.arch_name);
}

bool gemv_id(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const dpct::queue_ptr & stream) {
    const gpu_arch arch = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    if (!ptl::supports_gemm(arch, src0->type)) {
        return false;
    }

    return ptl::gemv_id(src0->type, src0->data, static_cast<const float *>(src1->data), static_cast<const int32_t *>(ids->data), static_cast<float *>(dst->data), src0->ne[0], src0->ne[1], ids->ne[0], src0->nb[2],
                        src1->ne[1] == 1 ? 0 : src1->nb[1], dst->nb[1], stream);
}

}  // namespace sycl_esimd
