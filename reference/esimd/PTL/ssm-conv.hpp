#pragma once

#include "../../common.hpp"

namespace ptl {

struct conv_history {
    int count = 0;
    std::array<float *, 16> destinations = {};
    std::array<uint32_t, 16> shifts = {};
};

bool concat_conv_history(ggml_backend_sycl_context & ctx, const ggml_tensor * concat, const conv_history & history);

bool supports_ssm_conv_silu_decode(ggml_backend_sycl_context & ctx, const ggml_tensor * dst, const ggml_tensor * silu_dst);
bool ssm_conv(ggml_backend_sycl_context & ctx, const ggml_tensor * dst, const ggml_tensor * silu_dst = nullptr);

}  // namespace ptl
