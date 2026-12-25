#include "ssm-conv.hpp"

namespace ptl {

bool concat_conv_history(ggml_backend_sycl_context & ctx, const ggml_tensor * concat, const conv_history & history) {
    const float * previous  = static_cast<const float *>(concat->src[0]->data);
    const float * projected = static_cast<const float *>(concat->src[1]->data);
    float *       output    = static_cast<float *>(concat->data);
    const int     tokens    = static_cast<int>(concat->src[1]->ne[0]);
    ctx.stream()->parallel_for(sycl::nd_range<1>(8192, 256), [=](sycl::nd_item<1> item) {
        const size_t channel = item.get_global_id(0);
        float        values[11];
        for (int j = 0; j < 3; ++j) {
            values[j] = previous[channel * 3 + j];
        }
        for (int t = 0; t < tokens; ++t) {
            values[3 + t] = projected[t * 8192 + channel];
        }
        for (int j = 0; j < tokens + 3; ++j) {
            output[channel * (tokens + 3) + j] = values[j];
        }
        for (int slot = 0; slot < history.count; ++slot) {
            for (int j = 0; j < 3; ++j) {
                history.destinations[slot][channel * 3 + j] = values[history.shifts[slot] + j];
            }
        }
    });
    return true;
}

bool supports_ssm_conv_silu_decode(ggml_backend_sycl_context & ctx, const ggml_tensor * dst, const ggml_tensor * silu_dst) {
    const gpu_arch arch = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    if ((arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u) || !dst || !silu_dst ||
        dst->op != GGML_OP_SSM_CONV || silu_dst->op != GGML_OP_UNARY ||
        ggml_get_unary_op(silu_dst) != GGML_UNARY_OP_SILU || silu_dst->src[0] != dst) {
        return false;
    }

    const ggml_tensor * input   = dst->src[0];
    const ggml_tensor * weights = dst->src[1];
    return input && weights && input->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 &&
           dst->type == GGML_TYPE_F32 && silu_dst->type == GGML_TYPE_F32 &&
           input->data && weights->data && silu_dst->data && ggml_is_contiguous(input) &&
           ggml_is_contiguous(weights) && ggml_is_contiguous(silu_dst) && ggml_are_same_shape(dst, silu_dst) &&
           dst->ne[0] == 8192 && dst->ne[1] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
           input->ne[0] == 4 && input->ne[1] == 8192 && input->ne[2] == 1 && input->ne[3] == 1 &&
           weights->ne[0] == 4 && weights->ne[1] == 8192 && weights->ne[2] == 1 && weights->ne[3] == 1;
}

bool ssm_conv(ggml_backend_sycl_context & ctx, const ggml_tensor * dst, const ggml_tensor * silu_dst) {
    const gpu_arch    arch    = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    if ((arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u) || dst->op != GGML_OP_SSM_CONV) {
        return false;
    }

    const ggml_tensor * input   = dst->src[0];
    const ggml_tensor * weights = dst->src[1];
    if (supports_ssm_conv_silu_decode(ctx, dst, silu_dst)) {
        const float * x   = static_cast<const float *>(input->data);
        const float * w   = static_cast<const float *>(weights->data);
        float *       out = static_cast<float *>(silu_dst->data);
        ctx.stream()->parallel_for(sycl::nd_range<1>(8192, 256), [=](sycl::nd_item<1> item) {
            const size_t channel = item.get_global_id(0);
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += x[channel * 4 + k] * w[channel * 4 + k];
            }
            out[channel] = sum / (1.0f + sycl::exp(-sum));
        });
        return true;
    }
    if (!input || !weights || input->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(input) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst) || weights->ne[0] != 4 ||
        input->ne[1] != weights->ne[1] || dst->ne[0] != input->ne[1] || dst->ne[1] < 512 || dst->ne[1] % 32 != 0 ||
        dst->ne[0] % 32 != 0 || dst->ne[2] != 1 || input->ne[0] != dst->ne[1] + 3 ||
        input->ne[1] > INT32_MAX || dst->ne[1] > INT32_MAX) {
        return false;
    }
    if (silu_dst != nullptr && (silu_dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(silu_dst) || !ggml_are_same_shape(dst, silu_dst))) {
        return false;
    }

    constexpr int tile = 32;
    constexpr int local = 256;
    const int     tokens   = static_cast<int>(dst->ne[1]);
    const int     channels = static_cast<int>(dst->ne[0]);
    const float * src      = static_cast<const float *>(input->data);
    const float * kernel   = static_cast<const float *>(weights->data);
    float *       output   = static_cast<float *>((silu_dst != nullptr ? silu_dst : dst)->data);
    const bool    apply_silu = silu_dst != nullptr;
    const size_t  groups   = size_t(tokens / tile) * (channels / tile);

    ctx.stream()->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> scratch(sycl::range<1>(tile * (tile + 1)), cgh);
        cgh.parallel_for(sycl::nd_range<1>(groups * local, local), [=](sycl::nd_item<1> item) {
            const int     lane       = static_cast<int>(item.get_local_id(0));
            const size_t  group      = item.get_group(0);
            const int     token_base = static_cast<int>(group % (tokens / tile)) * tile;
            const int     chan_base  = static_cast<int>(group / (tokens / tile)) * tile;
            const int     in_token   = lane % tile;
            const int     in_chan    = lane / tile;

            for (int i = 0; i < tile / (local / tile); ++i) {
                const int    channel = chan_base + in_chan + i * (local / tile);
                const int    token   = token_base + in_token;
                const size_t offset  = size_t(channel) * (tokens + 3) + token;
                const size_t weight  = size_t(channel) * 4;
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sum += src[offset + k] * kernel[weight + k];
                }
                scratch[(in_chan + i * (local / tile)) * (tile + 1) + in_token] = apply_silu ? sum / (1.0f + sycl::exp(-sum)) : sum;
            }
            item.barrier(sycl::access::fence_space::local_space);

            const int out_chan  = lane % tile;
            const int out_token = lane / tile;
            for (int i = 0; i < tile / (local / tile); ++i) {
                const int token = token_base + out_token + i * (local / tile);
                output[size_t(token) * channels + chan_base + out_chan] = scratch[out_chan * (tile + 1) + out_token + i * (local / tile)];
            }
        });
    });
    return true;
}

}  // namespace ptl
