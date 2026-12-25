#pragma once

#include "../../common.hpp"

namespace ptl {

bool moe(ggml_backend_sycl_context & ctx, const ggml_tensor * weights, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output);

}  // namespace ptl
