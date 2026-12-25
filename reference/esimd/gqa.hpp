#pragma once

#include "ggml-backend.h"

struct sycl_device_info;
struct ggml_backend_sycl_context;
struct ggml_tensor;

namespace sycl_esimd {

bool supports_gqa(const sycl_device_info & device, const ggml_tensor * query, const ggml_tensor * key, const ggml_tensor * value, const ggml_tensor * mask, const ggml_tensor * output);

GGML_BACKEND_API bool gqa(ggml_backend_sycl_context & ctx, ggml_tensor * output, float scale);

}  // namespace sycl_esimd
