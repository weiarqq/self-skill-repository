#pragma once

#include "common.hpp"
#include "ggml.h"

// The only public ops entry for GGML_OP_GATED_DELTA_NET.
bool ggml_sycl_gated_delta_net_ptl(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
bool ggml_sycl_supports_fused_gated_delta_net(const ggml_tensor * dst);
bool ggml_sycl_fused_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst, float * state_cache = nullptr);
