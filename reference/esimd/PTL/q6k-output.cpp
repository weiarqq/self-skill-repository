#include "q6k-output.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace {

using namespace sycl::ext::intel::esimd;
using fp16                              = sycl::half;
constexpr uint32_t output_rows_per_item = 4;

template <int Batch, bool Reordered> struct q6k_output_gemv_kernel {
    const block_q6_K * weights;
    const float *      input;
    float *            output;
    uint32_t           columns;
    uint32_t           rows;
    uint32_t           tokens;
    uint32_t           row_begin;
    uint32_t           row_count;

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t row   = row_begin + item.get_global_id(0) * output_rows_per_item;
        const uint32_t token = item.get_global_id(1) * Batch;
        if (row >= row_begin + row_count) {
            return;
        }
        const uint8_t *  data         = reinterpret_cast<const uint8_t *>(weights);
        const size_t     total_blocks = size_t(rows) * (columns / 256);
        const uint8_t *  qh_plane     = data + (Reordered ? total_blocks * 128 : offsetof(block_q6_K, qh));
        const int8_t *   sc_plane     = reinterpret_cast<const int8_t *>(data + (Reordered ? total_blocks * 192 : offsetof(block_q6_K, scales)));
        const uint8_t *  d_plane      = data + (Reordered ? total_blocks * 208 : offsetof(block_q6_K, d));
        simd<float, 128> sum[output_rows_per_item][Batch];
#pragma unroll
        for (int t = 0; t < Batch; ++t) {
#pragma unroll
            for (int r = 0; r < output_rows_per_item; ++r) {
                sum[r][t] = 0;
            }
        }
        for (uint32_t block = 0; block < columns / 256; ++block) {
            simd<float, 256> activations[Batch];
#pragma unroll
            for (int t = 0; t < Batch; ++t) {
                if (token + t < tokens) {
                    activations[t] = block_load<float, 256>(input + size_t(token + t) * columns + block * 256);
                }
            }
#pragma unroll
            for (int r = 0; r < output_rows_per_item; ++r) {
                const size_t       ib     = size_t(row + r) * (columns / 256) + block;
                simd<uint8_t, 128> low    = block_load<uint8_t, 128>(data + ib * (Reordered ? 128 : sizeof(block_q6_K)), properties{ alignment < Reordered ? 16 : 2 > });
                simd<uint8_t, 64>  high   = block_load<uint8_t, 64>(qh_plane + ib * (Reordered ? 64 : sizeof(block_q6_K)), properties{ alignment < Reordered ? 16 : 2 > });
                simd<int8_t, 16>   scales = block_load<int8_t, 16>(sc_plane + ib * (Reordered ? 16 : sizeof(block_q6_K)), properties{ alignment < Reordered ? 16 : 2 > });
                const float        delta  = *reinterpret_cast<const fp16 *>(d_plane + ib * (Reordered ? 2 : sizeof(block_q6_K)));
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    simd<int16_t, 128> q;
                    q.select<32, 1>(0)      = (low.select<32, 1>(half * 64) & 15) | ((high.select<32, 1>(half * 32) & 3) << 4);
                    q.select<32, 1>(32)     = (low.select<32, 1>(half * 64 + 32) & 15) | (((high.select<32, 1>(half * 32) >> 2) & 3) << 4);
                    q.select<32, 1>(64)     = (low.select<32, 1>(half * 64) >> 4) | (((high.select<32, 1>(half * 32) >> 4) & 3) << 4);
                    q.select<32, 1>(96)     = (low.select<32, 1>(half * 64 + 32) >> 4) | ((high.select<32, 1>(half * 32) >> 6) << 4);
                    simd<float, 128> values = q - int16_t(32);
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        values.select<16, 1>(g * 16) *= delta * float(scales[half * 8 + g]);
                    }
#pragma unroll
                    for (int t = 0; t < Batch; ++t) {
                        if (token + t < tokens) {
                            sum[r][t] += values * activations[t].template select<128, 1>(half * 128);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Batch; ++t) {
            if (token + t < tokens) {
#pragma unroll
                for (int r = 0; r < output_rows_per_item; ++r) {
                    output[size_t(token + t) * rows + row + r] = reduce<float>(sum[r][t], std::plus<>());
                }
            }
        }
    }
};

template <bool Reordered> struct q6k_output_gemm_kernel {
    static constexpr uint32_t low_stride   = Reordered ? 128 : sizeof(block_q6_K);
    static constexpr uint32_t high_stride  = Reordered ? 64 : sizeof(block_q6_K);
    static constexpr uint32_t scale_stride = Reordered ? 16 : sizeof(block_q6_K);
    static constexpr uint32_t delta_stride = Reordered ? 2 : sizeof(block_q6_K);
    const uint8_t *           weights;
    const fp16 *              input;
    float *                   output;
    uint32_t                  columns;
    uint32_t                  rows;
    uint32_t                  tokens;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }; }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        const uint32_t n = item.get_global_id(0) * 8;
        const uint32_t m = item.get_global_id(1) * 16;
        if (n >= rows) {
            return;
        }
        simd<uint32_t, 128> lane(0, 1);
        simd<uint32_t, 128> base = (lane / 16 + n) * (columns / 256);
        simd<uint32_t, 8>   meta_base(0, 1);
        meta_base                    = (meta_base + n) * (columns / 256);
        const size_t     blocks      = size_t(rows) * (columns / 256);
        const uint8_t *  high        = weights + (Reordered ? blocks * 128 : offsetof(block_q6_K, qh));
        const int8_t *   scales_base = reinterpret_cast<const int8_t *>(weights + (Reordered ? blocks * 192 : offsetof(block_q6_K, scales)));
        const fp16 *     delta_base  = reinterpret_cast<const fp16 *>(weights + (Reordered ? blocks * 208 : offsetof(block_q6_K, d)));
        simd<float, 128> accum       = 0;
        for (uint32_t kb = 0; kb < columns / 256; ++kb) {
            simd<fp16, 8> delta = gather<fp16, 8>(delta_base, (meta_base + kb) * delta_stride);
            for (uint32_t g = 0; g < 16; ++g) {
                const uint32_t      k       = g * 16;
                simd<uint32_t, 128> x       = lane % 16 + k;
                simd<uint32_t, 128> offsets = base + kb;
                simd<uint8_t, 128>  ql      = gather<uint8_t, 128>(weights, offsets * low_stride + (x / 128) * 64 + x % 64);
                simd<uint8_t, 128>  qh      = gather<uint8_t, 128>(high, offsets * high_stride + (x / 128) * 32 + x % 32);
                simd<int16_t, 128>  q       = ((ql >> ((k % 128) / 64 * 4)) & 15) | (((qh >> ((k % 128) / 32 * 2)) & 3) << 4);
                simd<fp16, 128>     w       = q - int16_t(32);
                simd<int8_t, 8>     scales  = gather<int8_t, 8>(scales_base, (meta_base + kb) * scale_stride + g);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    w.select<16, 1>(r * 16) *= fp16(float(fp16(delta[r])) * float(scales[r]) * 4.0f);
                }
                simd<fp16, 256> raw = load_2d<fp16, 16, 16>(const_cast<fp16 *>(input), columns * sizeof(fp16) - 1, tokens - 1, columns * sizeof(fp16) - 1, kb * 256 + k, m);
                simd<fp16, 256> a;
#pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    a.bit_cast_view<uint32_t>().select<16, 1>(pair * 16) = raw.bit_cast_view<uint32_t>().select<16, 8>(pair);
                }
                accum = xmx::dpas<8, 8, float, float, fp16, fp16>(accum, a, w);
            }
        }
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (m + t < tokens) {
                block_store<float, 8>(output + size_t(m + t) * rows + n, accum.select<8, 16>(t));
            }
        }
    }
};

template <int Batch, bool Reordered> void submit_output_gemv(sycl::queue & stream, const block_q6_K * weights, const float * input, float * output, uint32_t columns, uint32_t rows, uint32_t tokens) {
    constexpr uint32_t slice = 32768;
    for (uint32_t begin = 0; begin < rows; begin += slice) {
        const uint32_t count = std::min(slice, rows - begin);
        stream.parallel_for(sycl::nd_range<2>({ (count / output_rows_per_item + 15) / 16 * 16, (tokens + Batch - 1) / Batch }, { 16, 1 }),
                            q6k_output_gemv_kernel<Batch, Reordered>{ weights, input, output, columns, rows, tokens, begin, count });
    }
}

}  // namespace

namespace ptl {

bool q6k_output(ggml_backend_sycl_context & ctx, const ggml_tensor * weights, const ggml_tensor * input, ggml_tensor * output) {
    const gpu_arch   arch  = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    const auto *     extra = static_cast<const ggml_tensor_extra_gpu *>(weights->extra);
    if (input->ne[1] <= 8 || input->ne[1] > 32 || (arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u) || weights->type != GGML_TYPE_Q6_K || !extra ||
        extra->optimized_feature.ops_ptl || weights->ne[1] < 200000 || weights->ne[0] <= 0 || weights->ne[0] % 256 != 0 || weights->ne[1] % 8 != 0 || weights->ne[2] != 1 ||
        weights->ne[3] != 1 || input->ne[2] != 1 || input->ne[3] != 1 || input->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 || input->ne[1] < 1 || input->ne[0] != weights->ne[0] || !ggml_is_contiguous(weights) ||
        !ggml_is_contiguous(input) || !ggml_is_contiguous(output) || ggml_nbytes(weights) > UINT32_MAX || input->ne[1] > UINT32_MAX) {
        return false;
    }
    const uint32_t k      = weights->ne[0];
    const uint32_t n      = weights->ne[1];
    const uint32_t m      = input->ne[1];
    auto *         stream = ctx.stream();
    const auto *   w      = static_cast<const block_q6_K *>(weights->data);
    const auto *   x      = static_cast<const float *>(input->data);
    auto *         y      = static_cast<float *>(output->data);
    ggml_sycl_pool_alloc<fp16> converted(ctx.pool(), size_t(m) * k);
    fp16 *                     data = converted.get();
    stream->parallel_for(sycl::range<1>(size_t(m) * k), [=](sycl::id<1> i) { data[i] = fp16(x[i] * 0.25f); });
    if (extra->optimized_feature.reorder) {
        stream->parallel_for(sycl::nd_range<2>({ (n / 8 + 15) / 16 * 16, (m + 15) / 16 }, { 16, 1 }), q6k_output_gemm_kernel<true>{ reinterpret_cast<const uint8_t *>(w), data, y, k, n, m });
    } else {
        stream->parallel_for(sycl::nd_range<2>({ (n / 8 + 15) / 16 * 16, (m + 15) / 16 }, { 16, 1 }), q6k_output_gemm_kernel<false>{ reinterpret_cast<const uint8_t *>(w), data, y, k, n, m });
    }
    return true;
}

}  // namespace ptl
