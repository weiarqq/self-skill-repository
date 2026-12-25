#include "storecache.hpp"

bool supports_store_cache(const ggml_tensor * cache, const ggml_tensor * input, const ggml_tensor * indexes) {
    return cache != nullptr && input != nullptr && indexes != nullptr && (cache->type == GGML_TYPE_F16 || cache->type == GGML_TYPE_Q8_0) && (input->type == GGML_TYPE_F32 || input->type == GGML_TYPE_F16) &&
           (indexes->type == GGML_TYPE_I32 || indexes->type == GGML_TYPE_I64) && cache->ne[0] == input->ne[0] && cache->ne[0] % 128 == 0 && cache->ne[2] == 1 && cache->ne[3] == 1 && input->ne[2] == 1 && input->ne[3] == 1 &&
           indexes->ne[1] == 1 && indexes->ne[2] == 1 && indexes->ne[3] == 1 && ggml_is_contiguous(cache) && ggml_is_contiguous(input) && ggml_is_contiguous(indexes) && ggml_nelements(indexes) == ggml_nrows(input);
}

bool run_store_cache(sycl::queue * queue, ggml_tensor * cache, const ggml_tensor * input, const ggml_tensor * indexes) {
    if (!supports_store_cache(cache, input, indexes)) {
        return false;
    }

    const uint32_t token_len = static_cast<uint32_t>(ggml_nrows(input));
    const uint32_t head_num  = static_cast<uint32_t>(cache->ne[0] / 128);
    if (cache->type == GGML_TYPE_Q8_0) {
        StoreCacheQ80_xve(queue, static_cast<uint8_t *>(cache->data), input->data, indexes->data, token_len, head_num, 128, input->type, indexes->type);
    } else {
        StoreCacheFp16_xve(queue, static_cast<sycl::half *>(cache->data), input->data, indexes->data, token_len, head_num, 128, input->type, indexes->type);
    }
    return true;
}

template <typename IT, typename DT> bool StoreCacheQ80_xve_impl(void * stream, uint8_t * cache_data, const IT * inputs, const DT * indexes, uint32_t token_len, uint32_t head_num, uint32_t head_dim) {
    uint32_t cacheline_size = head_dim * head_num / 32 * 34;

    uint32_t threadx = head_dim * head_num / 128;
    uint32_t thready = token_len;

    sycl::range<2>    GlobalRange(threadx, thready);
    sycl::range<2>    LocalRange(1, 1);
    sycl::nd_range<2> Range(GlobalRange, LocalRange);

    sycl::queue * q = (sycl::queue *) stream;

    q->submit([&](handler & cgh) {
        cgh.parallel_for(Range, [=](nd_item<2> ndi) SYCL_ESIMD_KERNEL {
            uint32_t h = ndi.get_global_id(0);
            uint32_t j = ndi.get_global_id(1);

            uint32_t input_offset        = j * head_num * head_dim + h * 128;
            uint32_t index               = (uint32_t) indexes[j];
            uint32_t output_quant_offset = index * cacheline_size + h * 128;
            uint32_t output_scale_offset = index * cacheline_size + head_num * head_dim + h * 4 * sizeof(fp16);  // offset in bytes

            simd<float, 128>  inputData = block_load<IT, 128>(inputs + input_offset);
            simd<float, 128>  absData   = abs<float, 128>(inputData);
            simd<int8_t, 128> quantData;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                float max_value = hmax<float, float, 32>(absData.select<32, 1>(k * 32));
                float d         = max_value / 127.0f;
                float id        = (d == 0.0f) ? 0.0f : 1.0f / d;

                *(fp16 *) (cache_data + output_scale_offset + k * sizeof(fp16)) = (fp16) d;

                simd<float, 32> temp = inputData.select<32, 1>(k * 32) * id;

                quantData.select<32, 1>(k * 32) = rnde<float, 32>(temp);
            }

            block_store<int8_t, 128>((int8_t *) cache_data + output_quant_offset, quantData);
        });
    });
    return true;
}

template <typename IT, typename DT> bool StoreCacheFp16_xve_impl(void * stream, fp16 * cache_data, const IT * inputs, const DT * indexes, uint32_t token_len, uint32_t head_num, uint32_t head_dim) {
    const uint32_t row_size       = head_num * head_dim;
    const uint32_t cacheline_size = row_size * sizeof(fp16);

    uint32_t threadx = row_size / 128;
    uint32_t thready = token_len;

    sycl::range<2>    GlobalRange(threadx, thready);
    sycl::range<2>    LocalRange(1, 1);
    sycl::nd_range<2> Range(GlobalRange, LocalRange);

    sycl::queue * q = (sycl::queue *) stream;

    q->submit([&](handler & cgh) {
        cgh.parallel_for(Range, [=](nd_item<2> ndi) SYCL_ESIMD_KERNEL {
            uint32_t h = ndi.get_global_id(0);
            uint32_t j = ndi.get_global_id(1);

            uint32_t input_offset  = j * row_size + h * 128;
            uint32_t index         = (uint32_t) indexes[j];
            uint32_t output_offset = index * cacheline_size + h * 128 * sizeof(fp16);

            simd<fp16, 128> inputData = block_load<IT, 128>(inputs + input_offset);
            block_store<fp16, 128>((fp16 *) ((uint8_t *) cache_data + output_offset), inputData);
        });
    });
    return true;
}

bool StoreCacheQ80_xve(void * stream, uint8_t * cache, const void * inputs, const void * indexes, uint32_t token_len, uint32_t head_num, uint32_t head_dim, int input_precision, int index_precision) {
    if (input_precision == 0 && index_precision == GGML_TYPE_I64) {
       return StoreCacheQ80_xve_impl(stream, cache, (float *) inputs, (int64_t *) indexes, token_len, head_num, head_dim);
    } else if (input_precision == 0 && index_precision == GGML_TYPE_I32) {
       return  StoreCacheQ80_xve_impl(stream, cache, (float *) inputs, (int32_t *) indexes, token_len, head_num, head_dim);
    } else if (input_precision == 1 && index_precision == GGML_TYPE_I64) {
        return StoreCacheQ80_xve_impl(stream, cache, (fp16 *) inputs, (int64_t *) indexes, token_len, head_num, head_dim);
    } else if (input_precision == 1 && index_precision == GGML_TYPE_I32) {
        return StoreCacheQ80_xve_impl(stream, cache, (fp16 *) inputs, (int32_t *) indexes, token_len, head_num, head_dim);
    }
    return false;
}

bool StoreCacheFp16_xve(void * stream, fp16 * cache, const void * inputs, const void * indexes, uint32_t token_len, uint32_t head_num, uint32_t head_dim, int input_precision, int index_precision) {
    if ((head_num * head_dim) % 128 != 0) {
        return false;
    }

    if (input_precision == 0 && index_precision == GGML_TYPE_I64) {
        return StoreCacheFp16_xve_impl(stream, cache, (float *) inputs, (int64_t *) indexes, token_len, head_num, head_dim);
    } else if (input_precision == 0 && index_precision == GGML_TYPE_I32) {
        return StoreCacheFp16_xve_impl(stream, cache, (float *) inputs, (int32_t *) indexes, token_len, head_num, head_dim);
    } else if (input_precision == 1 && index_precision == GGML_TYPE_I64) {
        return StoreCacheFp16_xve_impl(stream, cache, (fp16 *) inputs, (int64_t *) indexes, token_len, head_num, head_dim);
    } else if (input_precision == 1 && index_precision == GGML_TYPE_I32) {
        return StoreCacheFp16_xve_impl(stream, cache, (fp16 *) inputs, (int32_t *) indexes, token_len, head_num, head_dim);
    }
    return false;
}


