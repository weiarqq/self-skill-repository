#pragma once

#include "../../common.hpp"

namespace ptl {

bool supports_moe_reduce(ggml_backend_sycl_context & ctx, const ggml_cgraph * graph, int node_idx, bool check_data = true);
int moe_reduce(ggml_backend_sycl_context & ctx, const ggml_cgraph * graph, int node_idx);

int shared_output(ggml_backend_sycl_context & ctx, const ggml_cgraph * graph, int node_idx);

}  // namespace ptl
