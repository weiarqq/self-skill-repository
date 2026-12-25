
#pragma once

#include "../sycl_hw.hpp"
#include "ggml.h"

#include <cstdint>

namespace sycl_shuffle {

bool shuffle_weights_soa(enum ggml_type input_type, const uint8_t * input, uint8_t * output, uint32_t input_len, uint32_t output_len, int64_t matrix_count);
bool shuffle_weights_soa(const ggml_tensor * tensor, const void * input, void * output);

void unshuffle_q51_weights(const uint8_t * input, uint8_t * output, uint32_t input_len, uint32_t output_len);

}  // namespace sycl_shuffle
