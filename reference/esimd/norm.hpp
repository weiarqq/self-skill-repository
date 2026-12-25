#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

bool runNormFusion(sycl::queue * queue,
                   uint8_t *     inputs,
                   uint8_t *     outputs,
                   float *       scale,
                   float *       bias,
                   uint32_t      token_len,
                    uint32_t      input_len,
                    uint32_t      input_stride,
                    uint32_t      output_stride,
                    uint32_t      norm_type,
                   uint32_t      input_precision,
                   uint32_t      output_precision);
