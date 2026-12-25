#pragma once

#include "../../common.hpp"

namespace ptl {

bool q6k_output(ggml_backend_sycl_context & ctx, const ggml_tensor * weights, const ggml_tensor * input, ggml_tensor * output);

}
