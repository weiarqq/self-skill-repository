#include "gate-up.hpp"

#include "../../fusion.hpp"

#ifdef GGML_SYCL_GATE_UP_FUSION
#    include "qk-gemm.hpp"
#endif

namespace ptl {

bool gate_up(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * input, const ggml_tensor * ids, ggml_tensor * output, ggml_glu_op activation, bool merged, bool check_data) {
#ifndef GGML_SYCL_GATE_UP_FUSION
    GGML_UNUSED(ctx);
    GGML_UNUSED(gate);
    GGML_UNUSED(up);
    GGML_UNUSED(input);
    GGML_UNUSED(ids);
    GGML_UNUSED(output);
    GGML_UNUSED(activation);
    GGML_UNUSED(merged);
    GGML_UNUSED(check_data);
    return false;
#else
    if (merged && (!ids || gate != up || gate->ne[1] % 2)) {
        return false;
    }
    const bool                       routed  = ids != nullptr;
    const gpu_arch                   arch    = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    const int64_t                    tokens  = routed ? input->ne[2] : input->ne[1];
    const int64_t                    columns = gate->ne[0];
    const int64_t                    rows    = gate->ne[1] / (merged ? 2 : 1);
    const ggml_backend_buffer_type_t type    = ggml_backend_sycl_buffer_type(ctx.device);
    if ((arch != gpu_arch::intel_gpu_ptl_h && arch != gpu_arch::intel_gpu_ptl_u) || !ctx.stream()->has_property<sycl::property::queue::in_order>() || !ctx.stream()->get_device().has(sycl::aspect::ext_intel_matrix) ||
        gate->type == GGML_TYPE_Q5_1 || (gate->type != GGML_TYPE_Q4_0 && !ptl::supports_gemm(arch, gate->type)) || up->type != gate->type || !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || !ggml_are_same_shape(gate, up) ||
        input->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 || tokens < 1 || tokens > 2048 || input->ne[0] != gate->ne[0] || input->ne[3] != 1 || gate->ne[3] != 1 || output->ne[3] != 1 || !ggml_is_contiguous(output) ||
        input->nb[0] != sizeof(float) || input->nb[1] % sizeof(float) || input->nb[2] % sizeof(float)) {
        return false;
    }
    if ((activation != GGML_GLU_OP_GEGLU && activation != GGML_GLU_OP_SWIGLU) || columns <= 0 || columns % ggml_blck_size(gate->type) || (tokens > 8 && columns % 64) || rows <= 0 || rows % 32 || columns > UINT32_MAX || rows > UINT32_MAX / sizeof(float) ||
        uint64_t(columns) * uint64_t(gate->ne[1]) > UINT32_MAX || gate->nb[2] > UINT32_MAX || up->nb[2] > UINT32_MAX) {
        return false;
    }
    if (routed) {
        if (gate->ne[2] < 1 || gate->ne[2] > INT32_MAX || ids->type != GGML_TYPE_I32 || ids->ne[0] < 1 || ids->ne[0] > gate->ne[2] || ids->ne[1] != tokens || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(int32_t) ||
            ids->nb[1] % sizeof(int32_t) || (input->ne[1] != 1 && input->ne[1] != ids->ne[0]) || output->ne[0] != rows || output->ne[1] != ids->ne[0] || output->ne[2] != tokens) {
            return false;
        }
        const uint64_t count    = uint64_t(tokens) * ids->ne[0];
        const uint64_t capacity = (count + 31 * uint64_t(gate->ne[2]) + 31) / 32 * 32;
        if (count > INT32_MAX || capacity > INT32_MAX || capacity > SIZE_MAX / size_t(columns) / sizeof(sycl::half) ||
            (tokens > 8 && uint64_t(gate->ne[2]) * 2 * sizeof(int32_t) > ctx.stream()->get_device().get_info<sycl::info::device::local_mem_size>())) {
            return false;
        }
    } else if (gate->ne[2] != 1 || input->ne[2] != 1 || !ggml_is_contiguous(input) || output->ne[0] != rows || output->ne[1] != tokens || output->ne[2] != 1) {
        return false;
    }
    if (!check_data) {
        return true;
    }
    const auto * ge = static_cast<const ggml_tensor_extra_gpu *>(gate->extra);
    const auto * ue = static_cast<const ggml_tensor_extra_gpu *>(up->extra);
    if (!ge || !ue || !gate->buffer || !up->buffer || ggml_backend_buffer_get_type(gate->buffer) != type || ggml_backend_buffer_get_type(up->buffer) != type) {
        return false;
    }
    if (gate->type == GGML_TYPE_Q4_0) {
        if (ge->optimized_feature.ops_ptl || ue->optimized_feature.ops_ptl || (gate->ne[2] > 1 && (ge->optimized_feature.reorder || ue->optimized_feature.reorder))) {
            return false;
        }
    } else if (!ge->optimized_feature.ops_ptl || !ue->optimized_feature.ops_ptl) {
        return false;
    }
    if (!output->data || reinterpret_cast<uintptr_t>(output->data) % 64 || reinterpret_cast<uintptr_t>(gate->data) % 64 || reinterpret_cast<uintptr_t>(up->data) % 64 || reinterpret_cast<uintptr_t>(input->data) % 16) {
        return false;
    }
    if (routed && reinterpret_cast<uintptr_t>(ids->data) % alignof(int32_t)) {
        return false;
    }
    if (tokens > 8 && (reinterpret_cast<uintptr_t>(input->data) % 64 || input->nb[1] % 64 || input->nb[2] % 64)) {
        return false;
    }
    const uintptr_t out_begin = reinterpret_cast<uintptr_t>(output->data);
    const uintptr_t out_end   = out_begin + ggml_nbytes(output);
    for (const ggml_tensor * src : { gate, up, input, ids }) {
        if (!src) {
            continue;
        }
        const uintptr_t begin = reinterpret_cast<uintptr_t>(src->data);
        if (!begin || (begin < out_end && out_begin < begin + ggml_nbytes(src))) {
            return false;
        }
    }

    if (routed) {
        return tokens <= 8 ? moe_gate_up_vq(ctx, gate, up, input, ids, output, activation, merged) : moe_gate_up_q(ctx, gate, up, input, ids, output, activation, merged);
    }
    return tokens <= 8 ? ffn_gate_up_vq(ctx, gate, up, input, output, activation) : ffn_gate_up_q(ctx, gate, up, input, output, activation);
#endif
}

#ifdef GGML_SYCL_GATE_UP_FUSION
static int moe_gate_up_merged(ggml_backend_sycl_context & ctx, ggml_cgraph * graph, int index, ggml_backend_graph_optimize_params * params) {
    if (index + 3 >= graph->n_nodes) {
        return 0;
    }
    const ggml_tensor * projection = graph->nodes[index];
    const ggml_tensor * gate       = graph->nodes[index + 1];
    const ggml_tensor * up         = graph->nodes[index + 2];
    ggml_tensor *       out        = graph->nodes[index + 3];
    if (projection->op != GGML_OP_MUL_MAT_ID || gate->op != GGML_OP_VIEW || up->op != GGML_OP_VIEW || out->op != GGML_OP_GLU || gate->src[0] != projection || up->src[0] != projection || gate->view_src != projection ||
        up->view_src != projection || out->src[0] != gate || out->src[1] != up || projection->type != GGML_TYPE_F32 || !ggml_is_contiguous(projection) || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(gate, up) || projection->ne[0] <= 0 || projection->ne[0] % 2 || gate->ne[0] != projection->ne[0] / 2 || gate->view_offs != 0 || up->view_offs != size_t(gate->ne[0]) * sizeof(float) ||
        ggml_get_op_params_i32(out, 1)) {
        return 0;
    }
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (gate->nb[d] != projection->nb[d] || up->nb[d] != projection->nb[d] || (d > 0 && gate->ne[d] != projection->ne[d])) {
            return 0;
        }
    }
    const ggml_glu_op activation = ggml_get_glu_op(out);
    if (activation != GGML_GLU_OP_GEGLU && activation != GGML_GLU_OP_SWIGLU) {
        return 0;
    }
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_GLU };
    const int     last  = index + 3;
    if (!ggml_can_fuse_subgraph(graph, index, 4, ops, &last, 1)) {
        return 0;
    }
    const ggml_tensor * weights = projection->src[0];
    if (weights->type == GGML_TYPE_Q4_K) {
        return 0;
    }
    if (params) {
        if (!gate_up(ctx, weights, weights, projection->src[1], projection->src[2], out, activation, true, false)) {
            return 0;
        }
        ggml_sycl_add_fusion_alloc_deps(params, graph, index, 4);
        return 3;
    }
    if (!gate_up(ctx, weights, weights, projection->src[1], projection->src[2], out, activation, true)) {
        return 0;
    }
    GGML_SYCL_DEBUG("%s: type=%s tokens=%lld\n", __func__, ggml_type_name(weights->type), (long long) out->ne[2]);
    return 3;
}
#endif

int ffn_gate_up(ggml_backend_sycl_context & ctx, ggml_cgraph * graph, int index, ggml_backend_graph_optimize_params * params) {
#ifndef GGML_SYCL_GATE_UP_FUSION
    GGML_UNUSED(ctx);
    GGML_UNUSED(graph);
    GGML_UNUSED(index);
    GGML_UNUSED(params);
    return 0;
#else
    if (index + 2 >= graph->n_nodes) {
        return 0;
    }
    const ggml_tensor * gate = graph->nodes[index];
    const ggml_tensor * up   = graph->nodes[index + 1];
    ggml_tensor *       out  = graph->nodes[index + 2];
    if (gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT || out->op != GGML_OP_GLU || out->src[0] != gate || out->src[1] != up || gate->src[1] != up->src[1]) {
        return 0;
    }
    const ggml_glu_op activation = ggml_get_glu_op(out);
    if ((activation != GGML_GLU_OP_GEGLU && activation != GGML_GLU_OP_SWIGLU) || ggml_get_op_params_i32(out, 1)) {
        return 0;
    }
    const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int     last  = index + 2;
    if (!ggml_can_fuse_subgraph(graph, index, 3, ops, &last, 1)) {
        return 0;
    }
    if (params) {
        if (!gate_up(ctx, gate->src[0], up->src[0], gate->src[1], nullptr, out, activation, false, false)) {
            return 0;
        }
        ggml_sycl_add_fusion_alloc_deps(params, graph, index, 3);
        return 2;
    }
    return gate_up(ctx, gate->src[0], up->src[0], gate->src[1], nullptr, out, activation) ? 2 : 0;
#endif
}

int moe_gate_up(ggml_backend_sycl_context & ctx, ggml_cgraph * graph, int index, ggml_backend_graph_optimize_params * params) {
#ifndef GGML_SYCL_GATE_UP_FUSION
    GGML_UNUSED(ctx);
    GGML_UNUSED(graph);
    GGML_UNUSED(index);
    GGML_UNUSED(params);
    return 0;
#else
    if (index + 2 >= graph->n_nodes) {
        return 0;
    }
    const int merged_skip = moe_gate_up_merged(ctx, graph, index, params);
    if (merged_skip) {
        return merged_skip;
    }
    const ggml_tensor * gate = graph->nodes[index];
    const ggml_tensor * up   = graph->nodes[index + 1];
    ggml_tensor *       out  = graph->nodes[index + 2];
    if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || out->op != GGML_OP_GLU || out->src[0] != gate || out->src[1] != up || gate->src[1] != up->src[1] || gate->src[2] != up->src[2]) {
        return 0;
    }
    const ggml_glu_op activation = ggml_get_glu_op(out);
    if ((activation != GGML_GLU_OP_GEGLU && activation != GGML_GLU_OP_SWIGLU) || ggml_get_op_params_i32(out, 1)) {
        return 0;
    }
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    const int     last  = index + 2;
    if (!ggml_can_fuse_subgraph(graph, index, 3, ops, &last, 1)) {
        return 0;
    }
    if (params) {
        if (!gate_up(ctx, gate->src[0], up->src[0], gate->src[1], gate->src[2], out, activation, false, false)) {
            return 0;
        }
        ggml_sycl_add_fusion_alloc_deps(params, graph, index, 3);
        return 2;
    }
    return gate_up(ctx, gate->src[0], up->src[0], gate->src[1], gate->src[2], out, activation) ? 2 : 0;
#endif
}

}  // namespace ptl
