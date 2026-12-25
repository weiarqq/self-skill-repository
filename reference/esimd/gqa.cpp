#include "gqa.hpp"

#include "ARL_S/gqa.hpp"
#include "PTL/gqa.hpp"

namespace sycl_esimd {

bool supports_gqa(const sycl_device_info & device, const ggml_tensor * query, const ggml_tensor * key, const ggml_tensor * value, const ggml_tensor * mask, const ggml_tensor * output) {
    const gpu_arch arch = device.hw_info.arch;
    const bool     supports_arl_s = arl_s::supports_gqa(arch, query, key, value, mask, output);
    const bool     supports_ptl   = ptl::supports_gqa(arch, query, key, value, mask, output);
    GGML_SYCL_DEBUG("ESIMD GQA route: arch=%s route=%s\n", device.hw_info.arch_name,
                    supports_arl_s ? "ARL-S" : supports_ptl ? "PTL" : "fallback");
    return supports_arl_s || supports_ptl;
}

bool gqa(ggml_backend_sycl_context & ctx, ggml_tensor * output, float scale) {
    const ggml_tensor * query = output->src[0];
    const ggml_tensor * key   = output->src[1];
    const ggml_tensor * value = output->src[2];
    const ggml_tensor * mask  = output->src[3];
    const gpu_arch      arch  = ggml_sycl_info().devices[ctx.device].hw_info.arch;

    if (arl_s::supports_gqa(arch, query, key, value, mask, output)) {
        return arl_s::gqa(ctx.stream(), query, key, value, mask, output, scale);
    }
    if (ptl::supports_gqa(arch, query, key, value, mask, output)) {
        return ptl::gqa(ctx, query, key, value, mask, output, scale);
    }

    return false;
}

}  // namespace sycl_esimd
