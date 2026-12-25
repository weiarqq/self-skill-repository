#include "moe-reduce.hpp"

#include "ggml-impl.h"

#include <sycl/ext/intel/esimd.hpp>

namespace ptl {

bool supports_moe_reduce(ggml_backend_sycl_context & ctx, const ggml_cgraph * graph, int node_idx, bool check_data) {
    if (!graph || node_idx < 0 || node_idx >= graph->n_nodes) {
        return false;
    }

    const gpu_arch    arch    = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    constexpr int     topk    = 8;
    constexpr int     nodes   = 1 + topk + topk - 1;
    if ((arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u) ||
        node_idx + nodes > graph->n_nodes || graph->nodes[node_idx]->op != GGML_OP_MUL) {
        return false;
    }

    const ggml_tensor * mul     = graph->nodes[node_idx];
    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    if (!experts || !weights) {
        return false;
    }
    const int64_t       hidden  = experts->ne[0];
    const int64_t       tokens  = experts->ne[2];
    if (experts->op != GGML_OP_MUL_MAT_ID || experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) ||
        !ggml_is_contiguous(mul) || experts->ne[1] != topk || weights->ne[0] != 1 || weights->ne[1] != topk ||
        weights->ne[2] != tokens || (tokens < 512 && (tokens < 1 || tokens > 8 || hidden < 1024)) || hidden < 128 || hidden % 128 != 0 ||
        experts->ne[3] != 1 || weights->ne[3] != 1 || tokens > INT32_MAX || hidden > INT32_MAX ||
        !ggml_are_same_shape(experts, mul)) {
        return false;
    }

    const bool all_views_first = graph->nodes[node_idx + 3]->op == GGML_OP_VIEW;
    ggml_op    ops[nodes];
    ops[0] = GGML_OP_MUL;
    for (int route = 0; route < topk; ++route) {
        const int           view_idx = all_views_first ? node_idx + route + 1 : node_idx + (route == 0 ? 1 : route * 2);
        const ggml_tensor * view     = graph->nodes[view_idx];
        ops[view_idx - node_idx]     = GGML_OP_VIEW;
        if (view->op != GGML_OP_VIEW || view->view_src != mul || view->type != GGML_TYPE_F32 ||
            view->ne[0] != hidden || view->ne[1] != tokens || view->ne[2] != 1 ||
            view->nb[0] != sizeof(float) || view->nb[1] != experts->nb[2] ||
            view->view_offs != size_t(route) * experts->nb[1]) {
            return false;
        }
    }
    const ggml_tensor * previous = graph->nodes[node_idx + 1];
    for (int route = 1; route < topk; ++route) {
        const int           add_idx  = all_views_first ? node_idx + topk + route : node_idx + route * 2 + 1;
        const int           view_idx = all_views_first ? node_idx + route + 1 : node_idx + route * 2;
        const ggml_tensor * add      = graph->nodes[add_idx];
        ops[add_idx - node_idx]      = GGML_OP_ADD;
        if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || add->src[0] != previous ||
            add->src[1] != graph->nodes[view_idx] || !ggml_is_contiguous(add)) {
            return false;
        }
        previous = add;
    }
    const int last = node_idx + nodes - 1;
    const ggml_tensor * output = graph->nodes[last];
    if (output->ne[0] != hidden || output->ne[1] != tokens || output->ne[2] != 1 || output->ne[3] != 1 ||
        !ggml_can_fuse_subgraph(graph, node_idx, nodes, ops, &last, 1)) {
        return false;
    }
    if (!check_data) {
        return true;
    }
    if (!output->data || !experts->data || !weights->data) {
        return false;
    }
    const uintptr_t out_begin = reinterpret_cast<uintptr_t>(output->data);
    const uintptr_t out_end   = out_begin + ggml_nbytes(output);
    for (const ggml_tensor * src : { experts, weights }) {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(src->data);
        if (begin < out_end && out_begin < begin + ggml_nbytes(src)) {
            GGML_SYCL_DEBUG("%s: rejected alias with %s\n", __func__, src->name);
            return false;
        }
    }
    return true;
}

int moe_reduce(ggml_backend_sycl_context & ctx, const ggml_cgraph * graph, int node_idx) {
    if (!supports_moe_reduce(ctx, graph, node_idx)) {
        return 0;
    }

    constexpr int     topk    = 8;
    constexpr int     nodes   = 1 + topk + topk - 1;
    const ggml_tensor * mul     = graph->nodes[node_idx];
    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const int64_t       hidden  = experts->ne[0];
    const int64_t       tokens  = experts->ne[2];
    const int           last    = node_idx + nodes - 1;
    const float * src     = static_cast<const float *>(experts->data);
    const float * route_w = static_cast<const float *>(weights->data);
    float *       dst     = static_cast<float *>(graph->nodes[last]->data);
    const size_t  count   = size_t(tokens) * hidden;
    ctx.stream()->parallel_for(sycl::range<1>(count / 128), [=](sycl::id<1> item) SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        const size_t  offset = size_t(item[0]) * 128;
        const size_t  token  = offset / hidden;
        const size_t  column = offset % hidden;
        simd<float, 128> sum = 0.0f;
#pragma unroll
        for (int route = 0; route < topk; ++route) {
            const simd<float, 128> value = block_load<float, 128>(src + (token * topk + route) * hidden + column);
            sum += value * route_w[token * topk + route];
        }
        block_store<float, 128>(dst + offset, sum);
    });
    GGML_SYCL_DEBUG("%s: fused Top-8, tokens=%lld, hidden=%lld\n", __func__, static_cast<long long>(tokens), static_cast<long long>(hidden));
    return nodes - 1;
}

int shared_output(ggml_backend_sycl_context & ctx, const ggml_cgraph * graph, int node_idx) {
    const gpu_arch arch = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    if (!graph || node_idx + 1 >= graph->n_nodes ||
        (arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u)) {
        return 0;
    }
    const ggml_tensor * mul = graph->nodes[node_idx];
    const ggml_tensor * add = graph->nodes[node_idx + 1];
    const ggml_tensor * shared = mul->src[0];
    const ggml_tensor * sigmoid = mul->src[1];
    if (mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD || !shared || !sigmoid ||
        shared->op != GGML_OP_MUL_MAT || !shared->src[0] || shared->src[0]->type != GGML_TYPE_Q8_0 ||
        shared->src[0]->ne[0] != 512 || shared->src[0]->ne[1] != 2048 ||
        sigmoid->op != GGML_OP_UNARY || ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID ||
        !sigmoid->src[0] || sigmoid->src[0]->op != GGML_OP_MUL_MAT ||
        add->src[0] == nullptr || add->src[1] != mul || mul->type != GGML_TYPE_F32 ||
        add->type != GGML_TYPE_F32 || shared->type != GGML_TYPE_F32 || sigmoid->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(shared) || !ggml_is_contiguous(sigmoid) ||
        !ggml_is_contiguous(mul) || !ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous(add) ||
        shared->ne[0] != 2048 || ggml_nelements(shared) != 2048 || ggml_nelements(sigmoid) != 1 ||
        !ggml_are_same_shape(shared, mul) || !ggml_are_same_shape(shared, add->src[0]) ||
        !ggml_are_same_shape(shared, add) || !shared->data || !sigmoid->data ||
        !add->src[0]->data || !add->data) {
        return 0;
    }
    const ggml_op ops[] = { GGML_OP_MUL, GGML_OP_ADD };
    const int output = node_idx + 1;
    if (!ggml_can_fuse_subgraph(graph, node_idx, 2, ops, &output, 1)) {
        return 0;
    }
    const uintptr_t out_begin = reinterpret_cast<uintptr_t>(add->data);
    const uintptr_t out_end   = out_begin + ggml_nbytes(add);
    const ggml_tensor * inputs[] = { shared, sigmoid, add->src[0] };
    for (const ggml_tensor * src : inputs) {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(src->data);
        if (begin < out_end && out_begin < begin + ggml_nbytes(src)) {
            GGML_SYCL_DEBUG("%s: rejected alias with %s\n", __func__, src->name);
            return 0;
        }
    }
    const float * routed = static_cast<const float *>(add->src[0]->data);
    const float * expert = static_cast<const float *>(shared->data);
    const float * gate   = static_cast<const float *>(sigmoid->data);
    float *       dst    = static_cast<float *>(add->data);
    ctx.stream()->parallel_for(sycl::range<1>(2048 / 128), [=](sycl::id<1> item) SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        const size_t offset = size_t(item[0]) * 128;
        const simd<float, 128> r = block_load<float, 128>(routed + offset);
        const simd<float, 128> s = block_load<float, 128>(expert + offset);
        block_store<float, 128>(dst + offset, r + s * gate[0]);
    });
    GGML_SYCL_DEBUG("%s: shared-gated output + routed MoE\n", __func__);
    return 1;
}

}  // namespace ptl
