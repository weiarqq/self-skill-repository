#include "ggml.h"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

using namespace sycl;
using namespace sycl::ext::intel::esimd;

typedef sycl::half fp16;

#define FP32_MIN (-3.4e+38F)


bool supports_store_cache(const ggml_tensor * cache, const ggml_tensor * input, const ggml_tensor * indexes);

bool run_store_cache(sycl::queue * queue, ggml_tensor * cache, const ggml_tensor * input, const ggml_tensor * indexes);

bool StoreCacheQ80_xve(void * stream, uint8_t * cache, const void * inputs, const void * indexes, uint32_t token_len, uint32_t head_num, uint32_t head_dim, int input_precision, int index_precision);

bool StoreCacheFp16_xve(void * stream, fp16 * cache, const void * inputs, const void * indexes, uint32_t token_len, uint32_t head_num, uint32_t head_dim, int input_precision, int index_precision);

