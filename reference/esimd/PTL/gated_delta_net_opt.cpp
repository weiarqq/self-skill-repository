#include "gated_delta_net_opt.hpp"

#include "gated-delta-net-chunk.hpp"

#include <cmath>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <type_traits>

namespace ggml_sycl_gdn_config {

template <int GRF = 256, int BV_SMALL = 4, int BV_DECODE = 8, int BV_PREFILL = 16> struct tuning {
    static constexpr int grf            = GRF;
    static constexpr int bv_small       = BV_SMALL;
    static constexpr int bv_decode      = BV_DECODE;
    static constexpr int bv_prefill     = BV_PREFILL;
    static constexpr int wide_heads     = 16;
    static constexpr int prefill_tokens = 64;
};

static bool supports_head_dim(int64_t d) {
    return d == 32 || d == 64 || d == 128;
}

template <int D, typename Tuning> struct kernel : Tuning {
    static_assert(D == 32 || D == 64 || D == 128, "unsupported GDN head dimension");
    static_assert(Tuning::grf == 128 || Tuning::grf == 256, "unsupported GDN GRF size");
    static constexpr int  head_dim = D;
    // Smaller heads are faster on the existing SIMT recurrent path.
    static constexpr bool use_mtp  = D == 128;
    // Smaller XMX dimensions need separate precision qualification.
    static constexpr bool use_xmx  = D == 128;
};

// Dispatch only the supported instances; the three algorithms remain independent.
template <typename Tuning, typename F> static bool dispatch_dim(int64_t d, const F & launch) {
    switch (d) {
        case 32:
            return launch(kernel<32, Tuning>{});
        case 64:
            return launch(kernel<64, Tuning>{});
        case 128:
            return launch(kernel<128, Tuning>{});
        default:
            return false;
    }
}

template <typename F> static bool dispatch(const ggml_backend_sycl_context & ctx, int64_t d, const F & launch) {
    const gpu_arch arch = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    switch (arch) {
        case gpu_arch::intel_gpu_ptl_h:
        case gpu_arch::intel_gpu_ptl_u:
            return dispatch_dim<tuning<256, 4, 8, 16>>(d, launch);
        default:
            // Retain the existing configuration until another device is measured.
            return dispatch_dim<tuning<>>(d, launch);
    }
}

}  // namespace ggml_sycl_gdn_config

namespace ggml_sycl_gdn_xmx {

using fp16 = sycl::half;
using sycl::ext::intel::esimd::block_load;
using sycl::ext::intel::esimd::block_store;
using sycl::ext::intel::esimd::convert;
using sycl::ext::intel::esimd::exp;
using sycl::ext::intel::esimd::overaligned_tag;
using sycl::ext::intel::esimd::simd;
namespace xmx        = sycl::ext::intel::esimd::xmx;
namespace oneapi_exp = sycl::ext::oneapi::experimental;

constexpr int BT = 8;
constexpr int BV = 8;

// BT=8 and BV=8 map the WY transform and state propagation to the first eight
// columns of the native FP16 DPAS M8xK16xN16 shape.
template <int D, int GRF> class chunk_prepare_kernel;
template <int D, int GRF> class chunk_recurrence_kernel;

template <int N> ESIMD_INLINE simd<float, N> load_aligned(const float * ptr) {
    return block_load<float, N>(ptr, overaligned_tag<16>{});
}

template <int N> ESIMD_INLINE void store_aligned(float * ptr, simd<float, N> value) {
    block_store<float, N>(ptr, value, overaligned_tag<16>{});
}

ESIMD_INLINE simd<fp16, 256> pack_b_16x16(simd<fp16, 128> src) {
    simd<fp16, 256> dst = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            dst[2 * (p * 16 + n) + 0] = src[(2 * p + 0) * 8 + n];
            dst[2 * (p * 16 + n) + 1] = src[(2 * p + 1) * 8 + n];
        }
    }
    return dst;
}

ESIMD_INLINE simd<float, 64> dpas_fp16_8x16x8(simd<float, 64> acc, simd<float, 128> a, simd<float, 128> b) {
    simd<fp16, 128>  a_fp16 = convert<fp16>(a);
    simd<fp16, 128>  b_fp16 = convert<fp16>(b);
    simd<fp16, 256>  b_vnni = pack_b_16x16(b_fp16);
    simd<float, 128> acc16  = 0.0f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc16.template select<8, 1>(m * 16) = acc.template select<8, 1>(m * 8);
    }
    acc16 = xmx::dpas<8, 8, float, float, fp16, fp16>(acc16, b_vnni, a_fp16);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc.template select<8, 1>(m * 8) = acc16.template select<8, 1>(m * 16);
    }
    return acc;
}

ESIMD_INLINE simd<float, 64> matmul_8x8(simd<float, 64> a, simd<float, 64> b) {
    simd<float, 128> a_pad = 0.0f;
    simd<float, 128> b_pad = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            a_pad[i * 16 + j] = a[i * 8 + j];
            b_pad[i * 8 + j]  = b[i * 8 + j];
        }
    }
    return dpas_fp16_8x16x8(simd<float, 64>(0.0f), a_pad, b_pad);
}

ESIMD_INLINE simd<float, 64> invert_unit_lower(simd<float, 64> l) {
    simd<float, 64> inv = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        inv[i * 8 + i] = 1.0f;
    }
#pragma unroll
    for (int i = 1; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < i; ++j) {
            float sum = 0.0f;
#pragma unroll
            for (int p = j; p < i; ++p) {
                sum += (float) l[i * 8 + p] * (float) inv[p * 8 + j];
            }
            inv[i * 8 + j] = -sum;
        }
    }
    return inv;
}

ESIMD_INLINE simd<float, 128> load_token_rows(const float * ptr, int64_t token_stride, int offset) {
    simd<float, 128> rows;
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        rows.template select<16, 1>(t * 16) = load_aligned<16>(ptr + t * token_stride + offset);
    }
    return rows;
}

ESIMD_INLINE simd<float, 128> transpose_8x16_to_16x8(simd<float, 128> src) {
    simd<float, 128> dst;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            dst[k * 8 + t] = src[t * 16 + k];
        }
    }
    return dst;
}

template <int D> ESIMD_INLINE simd<float, 128> state_block_16x8(const simd<float, BV * D> & state, int k0) {
    simd<float, 128> b;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            b[k * 8 + v] = state[v * D + k0 + k];
        }
    }
    return b;
}

ESIMD_INLINE simd<float, 8> chunk_gate_cumsum(const float * g, int64_t token_stride) {
    simd<float, 8> gs;
    float          sum = 0.0f;
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        sum += g[t * token_stride];
        gs[t] = sum;
    }
    return gs;
}

template <int D> ESIMD_INLINE void prepare_chunk(const float * k, const float * v, const float * g, const float * beta, float * w, float * u, int64_t k_token_stride, int64_t v_token_stride, int64_t gb_token_stride) {
    static_assert(D % 16 == 0, "XMX GDN requires complete K tiles");
    simd<float, 64> kkt = 0.0f;
#pragma unroll
    for (int d0 = 0; d0 < D; d0 += 16) {
        simd<float, 128> ka = load_token_rows(k, k_token_stride, d0);
        simd<float, 128> kb = transpose_8x16_to_16x8(ka);
        kkt                 = dpas_fp16_8x16x8(kkt, ka, kb);
    }

    simd<float, 8> gs = chunk_gate_cumsum(g, gb_token_stride);
    simd<float, 8> b;
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        b[t] = beta[t * gb_token_stride];
    }

    simd<float, 64> l = 0.0f;
#pragma unroll
    for (int i = 1; i < BT; ++i) {
#pragma unroll
        for (int j = 0; j < i; ++j) {
            l[i * 8 + j] = b[i] * kkt[i * 8 + j] * exp(gs[i] - gs[j]);
        }
    }
    simd<float, 64> inv = invert_unit_lower(l);

    simd<float, 128> inv_pad = 0.0f;
#pragma unroll
    for (int i = 0; i < BT; ++i) {
#pragma unroll
        for (int j = 0; j < BT; ++j) {
            inv_pad[i * 16 + j] = inv[i * 8 + j];
        }
    }

#pragma unroll
    for (int d0 = 0; d0 < D; d0 += 8) {
        simd<float, 128> bk = 0.0f;
        simd<float, 128> bv = 0.0f;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            simd<float, 8> kv = load_aligned<8>(k + t * k_token_stride + d0);
            simd<float, 8> vv = load_aligned<8>(v + t * v_token_stride + d0);
            float          wk = (float) b[t] * exp((float) gs[t]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                bk[t * 8 + j] = wk * kv[j];
                bv[t * 8 + j] = b[t] * vv[j];
            }
        }
        simd<float, 64> wo = dpas_fp16_8x16x8(simd<float, 64>(0.0f), inv_pad, bk);
        simd<float, 64> uo = dpas_fp16_8x16x8(simd<float, 64>(0.0f), inv_pad, bv);
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            store_aligned<8>(w + t * D + d0, wo.template select<8, 1>(t * 8));
            store_aligned<8>(u + t * D + d0, uo.template select<8, 1>(t * 8));
        }
    }
}

template <int D>
ESIMD_INLINE void run_chunks(const float * q,
                             const float * k,
                             const float * g,
                             const float * w,
                             const float * u,
                             const float * state_in,
                             float *       dst,
                             float *       state_out,
                             int64_t       q_token_stride,
                             int64_t       k_token_stride,
                             int64_t       gb_token_stride,
                             int64_t       out_token_stride,
                             int64_t       n_tokens,
                             int           v0,
                             float         scale) {
    simd<float, BV * D> state;
#pragma unroll
    for (int iv = 0; iv < BV; ++iv) {
        state.template select<D, 1>(iv * D) = load_aligned<D>(state_in + (v0 + iv) * D);
    }

    const int n_chunks = (int) (n_tokens / BT);
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const float * q_c = q + chunk * BT * q_token_stride;
        const float * k_c = k + chunk * BT * k_token_stride;
        const float * g_c = g + chunk * BT * gb_token_stride;
        const float * w_c = w + chunk * BT * D;
        const float * u_c = u + chunk * BT * D;

        simd<float, 64> ws = 0.0f;
        simd<float, 64> qs = 0.0f;
        simd<float, 64> qk = 0.0f;
#pragma unroll
        for (int d0 = 0; d0 < D; d0 += 16) {
            simd<float, 128> qa      = load_token_rows(q_c, q_token_stride, d0);
            simd<float, 128> sb      = state_block_16x8<D>(state, d0);
            simd<float, 128> kb_rows = load_token_rows(k_c, k_token_stride, d0);
            simd<float, 128> kb      = transpose_8x16_to_16x8(kb_rows);
            ws                       = dpas_fp16_8x16x8(ws, load_token_rows(w_c, D, d0), sb);
            qs                       = dpas_fp16_8x16x8(qs, qa, sb);
            qk                       = dpas_fp16_8x16x8(qk, qa, kb);
        }

        simd<float, 64> bnew;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            simd<float, 8> uv = load_aligned<8>(u_c + t * D + v0);
#pragma unroll
            for (int iv = 0; iv < BV; ++iv) {
                bnew[t * 8 + iv] = uv[iv] - ws[t * 8 + iv];
            }
        }

        simd<float, 8>  gs     = chunk_gate_cumsum(g_c, gb_token_stride);
        simd<float, 64> causal = 0.0f;
#pragma unroll
        for (int i = 0; i < BT; ++i) {
#pragma unroll
            for (int j = 0; j <= i; ++j) {
                causal[i * 8 + j] = qk[i * 8 + j] * exp(gs[i] - gs[j]);
            }
        }
        simd<float, 64> local = matmul_8x8(causal, bnew);
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            simd<float, 8> out;
            float          gate = exp((float) gs[t]);
#pragma unroll
            for (int iv = 0; iv < BV; ++iv) {
                out[iv] = (gate * qs[t * 8 + iv] + local[t * 8 + iv]) * scale;
            }
            store_aligned<8>(dst + (chunk * BT + t) * out_token_stride + v0, out);
        }

        simd<float, 64> bscaled;
        const float     gate_last = exp((float) gs[BT - 1]);
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            float gate = exp((float) gs[BT - 1] - (float) gs[t]);
#pragma unroll
            for (int iv = 0; iv < BV; ++iv) {
                bscaled[t * 8 + iv] = gate * bnew[t * 8 + iv];
            }
        }
        state *= gate_last;

        simd<float, 128> bb = 0.0f;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
#pragma unroll
            for (int iv = 0; iv < BV; ++iv) {
                bb[t * 8 + iv] = bscaled[t * 8 + iv];
            }
        }
#pragma unroll
        for (int d0 = 0; d0 < D; d0 += 8) {
            simd<float, 128> ka = 0.0f;
#pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
#pragma unroll
                for (int t = 0; t < BT; ++t) {
                    ka[kd * 16 + t] = k_c[t * k_token_stride + d0 + kd];
                }
            }
            simd<float, 64> update = dpas_fp16_8x16x8(simd<float, 64>(0.0f), ka, bb);
#pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
#pragma unroll
                for (int iv = 0; iv < BV; ++iv) {
                    state[iv * D + d0 + kd] += update[kd * 8 + iv];
                }
            }
        }
    }

#pragma unroll
    for (int iv = 0; iv < BV; ++iv) {
        store_aligned<D>(state_out + (v0 + iv) * D, state.template select<D, 1>(iv * D));
    }
}

// XMX prefill preparation entry. Each work item builds the W/U transform for one eight-token chunk.
template <int D, int GRF>
inline void launch_prepare(const float *   k,
                           const float *   v,
                           const float *   g,
                           const float *   beta,
                           float *         w,
                           float *         u,
                           int64_t         H,
                           int64_t         n_tokens,
                           int64_t         n_seqs,
                           int64_t         sk1,
                           int64_t         sk2,
                           int64_t         sk3,
                           int64_t         sv1,
                           int64_t         sv2,
                           int64_t         sv3,
                           int64_t         sb1,
                           int64_t         sb2,
                           int64_t         sb3,
                           int64_t         neqk1,
                           int64_t         rq3,
                           dpct::queue_ptr stream) {
    const int64_t                n_chunks = n_tokens / BT;
    const int64_t                work     = n_seqs * H * n_chunks;
    const oneapi_exp::properties properties{ sycl::ext::intel::experimental::grf_size<GRF> };
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for<chunk_prepare_kernel<D, GRF>>(sycl::range<1>((size_t) work), properties, [=](sycl::id<1> item) [[intel::sycl_explicit_simd]] {
            const int64_t id    = item[0];
            const int64_t chunk = id % n_chunks;
            const int64_t nh    = id / n_chunks;
            const int64_t h     = nh % H;
            const int64_t seq   = nh / H;
            const int64_t kh    = h % neqk1;
            const int64_t qseq  = seq / rq3;
            const int64_t t0    = chunk * BT;

            const float * k_c = k + qseq * sk3 + t0 * sk2 + kh * sk1;
            const float * v_c = v + seq * sv3 + t0 * sv2 + h * sv1;
            const float * g_c = g + seq * sb3 + t0 * sb2 + h * sb1;
            const float * b_c = beta + seq * sb3 + t0 * sb2 + h * sb1;
            float *       w_c = w + ((seq * H + h) * n_tokens + t0) * D;
            float *       u_c = u + ((seq * H + h) * n_tokens + t0) * D;
            prepare_chunk<D>(k_c, v_c, g_c, b_c, w_c, u_c, sk2, sv2, sb2);
        });
    });
}

// XMX prefill recurrence entry. It consumes the prepared chunks and writes the final recurrent state.
template <int D, int GRF>
inline void launch_recurrence(const float *   q,
                              const float *   k,
                              const float *   g,
                              const float *   w,
                              const float *   u,
                              const float *   state_in,
                              float *         dst,
                              float *         state_out,
                              int64_t         H,
                              int64_t         n_tokens,
                              int64_t         n_seqs,
                              int64_t         sq1,
                              int64_t         sq2,
                              int64_t         sq3,
                              int64_t         sk1,
                              int64_t         sk2,
                              int64_t         sk3,
                              int64_t         sb1,
                              int64_t         sb2,
                              int64_t         sb3,
                              int64_t         neqk1,
                              int64_t         rq3,
                              float           scale,
                              dpct::queue_ptr stream) {
    constexpr int                value_blocks = D / BV;
    const int64_t                work         = n_seqs * H * value_blocks;
    const oneapi_exp::properties properties{ sycl::ext::intel::experimental::grf_size<GRF> };
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for<chunk_recurrence_kernel<D, GRF>>(sycl::range<1>((size_t) work), properties, [=](sycl::id<1> item) [[intel::sycl_explicit_simd]] {
            const int64_t id     = item[0];
            const int     vblock = id % value_blocks;
            const int64_t nh     = id / value_blocks;
            const int64_t h      = nh % H;
            const int64_t seq    = nh / H;
            const int64_t qh     = h % neqk1;
            const int64_t qseq   = seq / rq3;
            const int     v0     = vblock * BV;

            const float * q_h   = q + qseq * sq3 + qh * sq1;
            const float * k_h   = k + qseq * sk3 + qh * sk1;
            const float * g_h   = g + seq * sb3 + h * sb1;
            const float * w_h   = w + (seq * H + h) * n_tokens * D;
            const float * u_h   = u + (seq * H + h) * n_tokens * D;
            const float * s_h   = state_in + (seq * H + h) * D * D;
            float *       dst_h = dst + (seq * n_tokens * H + h) * D;
            float *       so_h  = state_out + (seq * H + h) * D * D;
            run_chunks<D>(q_h, k_h, g_h, w_h, u_h, s_h, dst_h, so_h, sq2, sk2, sb2, H * D, n_tokens, v0, scale);
        });
    });
}

}  // namespace ggml_sycl_gdn_xmx

namespace ggml_sycl_gdn_mtp {

using sycl::ext::intel::esimd::block_load;
using sycl::ext::intel::esimd::block_store;
using sycl::ext::intel::esimd::exp;
using sycl::ext::intel::esimd::overaligned_tag;
using sycl::ext::intel::esimd::reduce;
using sycl::ext::intel::esimd::simd;
namespace oneapi_exp = sycl::ext::oneapi::experimental;

template <int T, int BV, int D>
ESIMD_INLINE void run_mtp_decode(const float * q,
                                 const float * k,
                                 const float * v,
                                 const float * g,
                                 const float * beta,
                                 const float * state_in,
                                 float *       dst,
                                 float *       state_out,
                                 int64_t       q_token_stride,
                                 int64_t       v_token_stride,
                                 int64_t       gb_token_stride,
                                 int64_t       out_token_stride,
                                 int64_t       state_slot_stride,
                                 int           K,
                                 int           v0,
                                 float         scale) {
    static_assert(D % BV == 0 && BV % 4 == 0, "invalid GDN value tile");
    simd<float, BV * D> state;
#pragma unroll
    for (int iv = 0; iv < BV; ++iv) {
        state.template select<D, 1>(iv * D) = block_load<float, D>(state_in + (v0 + iv) * D, overaligned_tag<16>{});
    }

    simd<float, D>  q_cur    = block_load<float, D>(q, overaligned_tag<16>{});
    simd<float, D>  k_cur    = block_load<float, D>(k, overaligned_tag<16>{});
    simd<float, BV> v_cur    = block_load<float, BV>(v + v0, overaligned_tag<16>{});
    float           gate_cur = exp(g[0]);
    float           beta_cur = beta[0];

#pragma unroll
    for (int t = 0; t < T; ++t) {
        simd<float, D>  q_next;
        simd<float, D>  k_next;
        simd<float, BV> v_next;
        float           gate_next = 0.0f;
        float           beta_next = 0.0f;

        if (t + 1 < T) {
            q_next    = block_load<float, D>(q + (t + 1) * q_token_stride, overaligned_tag<16>{});
            k_next    = block_load<float, D>(k + (t + 1) * q_token_stride, overaligned_tag<16>{});
            v_next    = block_load<float, BV>(v + (t + 1) * v_token_stride + v0, overaligned_tag<16>{});
            gate_next = exp(g[(t + 1) * gb_token_stride]);
            beta_next = beta[(t + 1) * gb_token_stride];
        }

        simd<float, BV> out;
#pragma unroll
        for (int iv = 0; iv < BV; ++iv) {
            simd<float, D> s_row = state.template select<D, 1>(iv * D);
            s_row *= gate_cur;
            const float kv    = reduce<float>(s_row * k_cur, std::plus<>{});
            const float delta = (v_cur[iv] - kv) * beta_cur;
            s_row += k_cur * delta;
            state.template select<D, 1>(iv * D) = s_row;
            out[iv]                             = reduce<float>(s_row * q_cur, std::plus<>{}) * scale;
        }
        block_store<float, BV>(dst + t * out_token_stride + v0, out, overaligned_tag<16>{});

        const int target_slot = T - 1 - t;
        if (target_slot < K) {
            float * snapshot = state_out + target_slot * state_slot_stride;
#pragma unroll
            for (int iv = 0; iv < BV; ++iv) {
                block_store<float, D>(snapshot + (v0 + iv) * D, state.template select<D, 1>(iv * D), overaligned_tag<16>{});
            }
        }

        if (t + 1 < T) {
            q_cur    = q_next;
            k_cur    = k_next;
            v_cur    = v_next;
            gate_cur = gate_next;
            beta_cur = beta_next;
        }
    }
}

template <int T, int BV, int D, int GRF>
inline void mtp_decode_launch(const float *   q,
                              const float *   k,
                              const float *   v,
                              const float *   g,
                              const float *   beta,
                              const float *   state_in,
                              float *         dst,
                              float *         state_out,
                              int64_t         H,
                              int64_t         n_seqs,
                              int64_t         sq1,
                              int64_t         sq2,
                              int64_t         sq3,
                              int64_t         sv1,
                              int64_t         sv2,
                              int64_t         sv3,
                              int64_t         sb1,
                              int64_t         sb2,
                              int64_t         sb3,
                              int64_t         neqk1,
                              int64_t         rq3,
                              int64_t         state_slot_stride,
                              int             K,
                              float           scale,
                              dpct::queue_ptr stream) {
    constexpr int                value_blocks = D / BV;
    const int64_t                work         = n_seqs * H * value_blocks;
    const oneapi_exp::properties properties{ sycl::ext::intel::experimental::grf_size<GRF> };

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::range<1>((size_t) work), properties, [=](sycl::id<1> item) [[intel::sycl_explicit_simd]] {
            const int64_t id     = item[0];
            const int     vblock = id % value_blocks;
            const int64_t nh     = id / value_blocks;
            const int64_t h      = nh % H;
            const int64_t seq    = nh / H;
            const int64_t qh     = h % neqk1;
            const int64_t qseq   = seq / rq3;
            const int     v0     = vblock * BV;

            const float * q_h   = q + qseq * sq3 + qh * sq1;
            const float * k_h   = k + qseq * sq3 + qh * sq1;
            const float * v_h   = v + seq * sv3 + h * sv1;
            const float * g_h   = g + seq * sb3 + h * sb1;
            const float * b_h   = beta + seq * sb3 + h * sb1;
            const float * s_h   = state_in + (seq * H + h) * D * D;
            float *       dst_h = dst + (seq * T * H + h) * D;
            float *       so_h  = state_out + (seq * H + h) * D * D;

            run_mtp_decode<T, BV, D>(q_h, k_h, v_h, g_h, b_h, s_h, dst_h, so_h, sq2, sv2, sb2, H * D, state_slot_stride, K, v0, scale);
        });
    });
}

// ESIMD entry for short decode batches.
template <typename Config>
inline bool launch_dispatch(int64_t         n_tokens,
                            const float *   q,
                            const float *   k,
                            const float *   v,
                            const float *   g,
                            const float *   beta,
                            const float *   state_in,
                            float *         dst,
                            float *         state_out,
                            int64_t         H,
                            int64_t         n_seqs,
                            int64_t         sq1,
                            int64_t         sq2,
                            int64_t         sq3,
                            int64_t         sv1,
                            int64_t         sv2,
                            int64_t         sv3,
                            int64_t         sb1,
                            int64_t         sb2,
                            int64_t         sb3,
                            int64_t         neqk1,
                            int64_t         rq3,
                            int64_t         state_slot_stride,
                            int             K,
                            float           scale,
                            bool            wide,
                            dpct::queue_ptr stream) {
    const auto launch = [&](auto tokens) {
        constexpr int T = decltype(tokens)::value;
        if (wide) {
            mtp_decode_launch<T, Config::bv_decode, Config::head_dim, Config::grf>(q, k, v, g, beta, state_in, dst, state_out, H, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, state_slot_stride, K, scale, stream);
        } else {
            mtp_decode_launch<T, Config::bv_small, Config::head_dim, Config::grf>(q, k, v, g, beta, state_in, dst, state_out, H, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, state_slot_stride, K, scale, stream);
        }
        return true;
    };
    switch (n_tokens) {
        case 1:
            return launch(std::integral_constant<int, 1>{});
        case 2:
            return launch(std::integral_constant<int, 2>{});
        case 3:
            return launch(std::integral_constant<int, 3>{});
        case 4:
            return launch(std::integral_constant<int, 4>{});
        case 5:
            return launch(std::integral_constant<int, 5>{});
        case 6:
            return launch(std::integral_constant<int, 6>{});
        case 7:
            return launch(std::integral_constant<int, 7>{});
        case 8:
            return launch(std::integral_constant<int, 8>{});
        default:
            return false;
    }
}

}  // namespace ggml_sycl_gdn_mtp

namespace ggml_sycl_fused_gdn {

using sycl::ext::intel::esimd::block_load;
using sycl::ext::intel::esimd::block_store;
using sycl::ext::intel::esimd::exp;
using sycl::ext::intel::esimd::log;
using sycl::ext::intel::esimd::overaligned_tag;
using sycl::ext::intel::esimd::reduce;
using sycl::ext::intel::esimd::simd;
using sycl::ext::intel::esimd::sqrt;
namespace oneapi_exp = sycl::ext::oneapi::experimental;

template <int D, int GRF>
inline void prepare(const float *   qkv,
                    const float *   alpha,
                    const float *   beta,
                    const float *   dt,
                    const float *   state_scale,
                    float *         q_inv,
                    float *         k_inv,
                    float *         gates,
                    float *         betas,
                    int64_t         H,
                    int64_t         H_k,
                    int64_t         n_tokens,
                    float           eps,
                    bool            rms_norm,
                    dpct::queue_ptr stream) {
    const int64_t q_size     = D * H_k;
    const int64_t qkv_stride = D * (2 * H_k + H);
    const oneapi_exp::properties properties{ sycl::ext::intel::experimental::grf_size<GRF> };

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::range<1>((size_t) (n_tokens * H)), properties,
                [=](sycl::id<1> item) [[intel::sycl_explicit_simd]] {
            const int64_t i = item[0];
            const int64_t t = i / H;
            const int64_t h = i % H;
            const float * token = qkv + t * qkv_stride;

            if (h < H_k) {
                const simd<float, D> q = block_load<float, D>(token + h * D, overaligned_tag<16>{});
                const simd<float, D> k = block_load<float, D>(token + q_size + h * D, overaligned_tag<16>{});
                const float          q_len = sqrt(reduce<float>(q * q, std::plus<>{}) + (rms_norm ? eps : 0.0f));
                const float          k_len = sqrt(reduce<float>(k * k, std::plus<>{}) + (rms_norm ? eps : 0.0f));
                q_inv[t * H_k + h]         = 1.0f / (rms_norm || q_len > eps ? q_len : eps);
                k_inv[t * H_k + h]         = 1.0f / (rms_norm || k_len > eps ? k_len : eps);
            }

            const float alpha_v = alpha[t * H + h] + dt[h];
            gates[i]            = exp(state_scale[h] * (alpha_v > 20.0f ? alpha_v : sycl::log1p(exp(alpha_v))));
            betas[i] = 1.0f / (1.0f + exp(-beta[t * H + h]));
        });
    });
}

template <int D, int BV, int GRF, bool INLINE_PREPARE = false>
inline void launch(const float *   qkv,
                   const float *   state_in,
                   const float *   q_inv,
                   const float *   k_inv,
                   const float *   gates,
                   const float *   betas,
                   float *         dst,
                   float *         state_out,
                   int64_t         H,
                   int64_t         H_k,
                   int64_t         n_tokens,
                   int64_t         K,
                   dpct::queue_ptr stream,
                   const float *   alpha       = nullptr,
                   const float *   raw_beta    = nullptr,
                   const float *   dt          = nullptr,
                   const float *   state_scale = nullptr,
                   float           eps         = 0.0f,
                   bool            rms_norm    = false) {
    static_assert(D % BV == 0 && BV % 4 == 0, "invalid GDN value tile");
    constexpr int value_blocks = D / BV;
    const int64_t q_size       = D * H_k;
    const int64_t qkv_stride   = D * (2 * H_k + H);
    const int64_t state_stride = D * D * H;
    const float output_scale   = 1.0f / std::sqrt((float) D);
    const oneapi_exp::properties properties{ sycl::ext::intel::experimental::grf_size<GRF> };

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::range<1>((size_t) (H * value_blocks)), properties,
                [=](sycl::id<1> item) [[intel::sycl_explicit_simd]] {
            const int64_t id     = item[0];
            const int64_t h      = id / value_blocks;
            const int64_t row0   = id % value_blocks * BV;
            const int64_t hk     = h % H_k;
            simd<float, BV * D> state;
#pragma unroll
            for (int iv = 0; iv < BV; ++iv) {
                state.template select<D, 1>(iv * D) = block_load<float, D>(
                        state_in + h * D * D + (row0 + iv) * D, overaligned_tag<16>{});
            }

            for (int64_t t = 0; t < n_tokens; ++t) {
                const float * token = qkv + t * qkv_stride;
                simd<float, D> q = block_load<float, D>(token + hk * D, overaligned_tag<16>{});
                simd<float, D> k = block_load<float, D>(token + q_size + hk * D, overaligned_tag<16>{});
                float          gate;
                float          beta_v;
                if constexpr (INLINE_PREPARE) {
                    const float q_len = sqrt(reduce<float>(q * q, std::plus<>{}) + (rms_norm ? eps : 0.0f));
                    const float k_len = sqrt(reduce<float>(k * k, std::plus<>{}) + (rms_norm ? eps : 0.0f));
                    q *= 1.0f / (rms_norm || q_len > eps ? q_len : eps);
                    k *= 1.0f / (rms_norm || k_len > eps ? k_len : eps);
                    const float a = alpha[t * H + h] + dt[h];
                    gate          = exp(state_scale[h] * (a > 20.0f ? a : sycl::log1p(exp(a))));
                    beta_v        = 1.0f / (1.0f + exp(-raw_beta[t * H + h]));
                } else {
                    q *= q_inv[t * H_k + hk];
                    k *= k_inv[t * H_k + hk];
                    gate   = gates[t * H + h];
                    beta_v = betas[t * H + h];
                }
                const simd<float, BV> v = block_load<float, BV>(
                        token + 2 * q_size + h * D + row0, overaligned_tag<16>{});
                simd<float, BV> out;

#pragma unroll
                for (int iv = 0; iv < BV; ++iv) {
                    simd<float, D> row = state.template select<D, 1>(iv * D);
                    row *= gate;
                    const float delta = (v[iv] - reduce<float>(row * k, std::plus<>{})) * beta_v;
                    row += k * delta;
                    state.template select<D, 1>(iv * D) = row;
                    out[iv] = reduce<float>(row * q, std::plus<>{}) * output_scale;
                }
                block_store<float, BV>(dst + (t * H + h) * D + row0, out, overaligned_tag<16>{});

                const int64_t slot = n_tokens - 1 - t;
                if (slot < K) {
#pragma unroll
                    for (int iv = 0; iv < BV; ++iv) {
                        block_store<float, D>(state_out + slot * state_stride + h * D * D + (row0 + iv) * D,
                                state.template select<D, 1>(iv * D), overaligned_tag<16>{});
                    }
                }
            }
        });
    });
}

}  // namespace ggml_sycl_fused_gdn

namespace ggml_sycl_gdn_opt {

enum path : unsigned {
    path_none = 0,
    path_mtp  = 1u << 0,
    path_xmx  = 1u << 1,
    path_all  = path_mtp | path_xmx,
};

// Optimized route entry. Unsupported devices, tensor layouts, KDA inputs, or sequence shapes return false for recurrent fallback.
bool try_launch(ggml_backend_sycl_context & ctx, ggml_tensor * dst, unsigned paths) {
    if (paths == path_none) {
        return false;
    }

    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    if (src_q == nullptr || src_k == nullptr || src_v == nullptr || src_g == nullptr || src_beta == nullptr || src_state == nullptr || src_q->type != GGML_TYPE_F32 || src_k->type != GGML_TYPE_F32 || src_v->type != GGML_TYPE_F32 ||
        src_g->type != GGML_TYPE_F32 || src_beta->type != GGML_TYPE_F32 || src_state->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(src_q) || !ggml_is_contiguous_rows(src_k) ||
        !ggml_is_contiguous_rows(src_v) || !ggml_are_same_stride(src_q, src_k) || !ggml_is_contiguous(src_g) || !ggml_is_contiguous(src_beta) || !ggml_are_same_shape(src_g, src_beta) || !ggml_is_contiguous(src_state)) {
        return false;
    }

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t, nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t, nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;
    const bool    kda      = src_g->ne[0] == S_v;
    const int     K        = ggml_get_op_params_i32(dst, 0);

    if (!ggml_sycl_gdn_config::supports_head_dim(S_v) || H <= 0 || n_tokens <= 0 || neq0 != S_v || nek0 != S_v || neq1 != nek1 || neq1 <= 0 || H % neq1 != 0 || neq2 != n_tokens || nek2 != n_tokens || neq3 <= 0 || nek3 != neq3 ||
        n_seqs <= 0 || n_seqs % neq3 != 0 || src_g->ne[0] != 1 || src_g->ne[1] != H || src_g->ne[2] != n_tokens || src_g->ne[3] != n_seqs || src_state->ne[0] != S_v || src_state->ne[1] != S_v || src_state->ne[2] != H ||
        src_state->ne[3] != n_seqs || kda) {
        return false;
    }

    const int64_t sq1   = nbq1 / sizeof(float);
    const int64_t sq2   = nbq2 / sizeof(float);
    const int64_t sq3   = nbq3 / sizeof(float);
    const int64_t sv1   = nbv1 / sizeof(float);
    const int64_t sv2   = nbv2 / sizeof(float);
    const int64_t sv3   = nbv3 / sizeof(float);
    const int64_t sb1   = nbb1 / sizeof(float);
    const int64_t sb2   = nbb2 / sizeof(float);
    const int64_t sb3   = nbb3 / sizeof(float);
    const int64_t rq3   = n_seqs / neq3;
    const float   scale = 1.0f / std::sqrt((float) S_v);

    const float * q_d   = (const float *) src_q->data;
    const float * k_d   = (const float *) src_k->data;
    const float * v_d   = (const float *) src_v->data;
    const float * g_d   = (const float *) src_g->data;
    const float * b_d   = (const float *) src_beta->data;
    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;

    dpct::queue_ptr stream = ctx.stream();
    sycl::device    device = stream->get_device();
    if (!gpu_has_xmx(device)) {
        return false;
    }

    return ggml_sycl_gdn_config::dispatch(ctx, S_v, [&](auto config) {
        using Config = decltype(config);
        if constexpr (Config::use_mtp) {
            if ((paths & path_mtp) != 0 && ggml_sycl_gdn_mtp::launch_dispatch<Config>(n_tokens, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neq1, rq3, state_slot_stride, K, scale,
                                                                                      H * n_seqs >= Config::wide_heads, stream)) {
                return true;
            }
        }

        if constexpr (Config::use_xmx) {
            if ((paths & path_xmx) != 0 && K == 1 && n_tokens >= Config::prefill_tokens && n_tokens % ggml_sycl_gdn_xmx::BT == 0) {
                const size_t                work_elems = (size_t) n_seqs * n_tokens * H * S_v;
                ggml_sycl_pool_alloc<float> w_alloc(ctx.pool(), work_elems);
                ggml_sycl_pool_alloc<float> u_alloc(ctx.pool(), work_elems);

                if (w_alloc.ptr != nullptr && u_alloc.ptr != nullptr) {
                    ggml_sycl_gdn_xmx::launch_prepare<Config::head_dim, Config::grf>(k_d, v_d, g_d, b_d, w_alloc.ptr, u_alloc.ptr, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neq1, rq3, stream);
                    ggml_sycl_gdn_xmx::launch_recurrence<Config::head_dim, Config::grf>(q_d, k_d, g_d, w_alloc.ptr, u_alloc.ptr, s_d, dst_d, state_d, H, n_tokens, n_seqs, sq1, sq2, sq3, sq1, sq2, sq3, sb1, sb2, sb3, neq1, rq3, scale,
                                                                                        stream);
                    return true;
                }
            }
        }
        return false;
    });
}

}  // namespace ggml_sycl_gdn_opt

// The single public ops entry called by the SYCL backend for GGML_OP_GATED_DELTA_NET.
bool ggml_sycl_gated_delta_net_ptl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/6);

    return ggml_sycl_gdn_opt::try_launch(ctx, dst, ggml_sycl_gdn_opt::path_all);
}

bool ggml_sycl_supports_fused_gated_delta_net(const ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_FUSED_GATED_DELTA_NET || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * qkv         = dst->src[0];
    const ggml_tensor * alpha       = dst->src[1];
    const ggml_tensor * beta        = dst->src[2];
    const ggml_tensor * state       = dst->src[3];
    const ggml_tensor * dt          = dst->src[4];
    const ggml_tensor * state_scale = dst->src[5];
    if (!qkv || !alpha || !beta || !state || !dt || !state_scale) {
        return false;
    }
    const int64_t H_k               = ggml_get_op_params_i32(dst, 0);
    const int64_t K                 = ggml_get_op_params_i32(dst, 1);
    const int64_t H                 = state->ne[2];
    const int64_t n_tokens          = qkv->ne[1];
    const int64_t D                 = state->ne[0];

    return qkv->type == GGML_TYPE_F32 && alpha->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 && state->type == GGML_TYPE_F32 && dt->type == GGML_TYPE_F32 && state_scale->type == GGML_TYPE_F32 &&
           ggml_sycl_gdn_config::supports_head_dim(D) && state->ne[1] == D && state->ne[3] == 1 && H > 0 && H_k > 0 && H % H_k == 0 && K >= 1 && n_tokens > 0 && qkv->ne[0] == D * (2 * H_k + H) && qkv->ne[2] == 1 && qkv->ne[3] == 1 &&
           alpha->ne[0] == H && alpha->ne[1] == n_tokens && alpha->ne[2] == 1 && alpha->ne[3] == 1 && beta->ne[0] == 1 && beta->ne[1] == H && beta->ne[2] == n_tokens && beta->ne[3] == 1 && ggml_nelements(dt) == H &&
           ggml_nelements(state_scale) == H && dst->ne[0] == D * H && dst->ne[1] == n_tokens + K * D && dst->ne[2] == 1 && dst->ne[3] == 1 && ggml_is_contiguous(dst) && ggml_is_contiguous(qkv) && ggml_is_contiguous(alpha) &&
           ggml_is_contiguous(beta) && ggml_is_contiguous(state) && ggml_is_contiguous(dt) && ggml_is_contiguous(state_scale);
}

bool ggml_sycl_fused_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst, float * state_cache) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/6);
    if (!ggml_sycl_supports_fused_gated_delta_net(dst)) {
        return false;
    }

    const ggml_tensor * qkv         = dst->src[0];
    const ggml_tensor * alpha       = dst->src[1];
    const ggml_tensor * beta        = dst->src[2];
    const ggml_tensor * state       = dst->src[3];
    const ggml_tensor * dt          = dst->src[4];
    const ggml_tensor * state_scale = dst->src[5];
    const int64_t H_k               = ggml_get_op_params_i32(dst, 0);
    const int64_t K                 = ggml_get_op_params_i32(dst, 1);
    const float eps                 = ggml_get_op_params_f32(dst, 2);
    // The private fusion descriptor distinguishes additive RMS epsilon from the L2 clamp.
    const bool          rms_norm            = ggml_get_op_params_i32(dst, 3) != 0;
    const int64_t H                 = state->ne[2];
    const int64_t n_tokens          = qkv->ne[1];

    const int64_t  attn_elems = state->ne[0] * H * n_tokens;
    float * state_out = state_cache != nullptr ? state_cache : (float *) dst->data + attn_elems;
    const gpu_arch arch       = ggml_sycl_info().devices[ctx.device].hw_info.arch;
    if (state->ne[0] == 128 && H == 32 && H_k == 16 && K == 1 && state_cache == nullptr && n_tokens >= ggml_sycl_gdn_chunk::MIN_TOKENS && n_tokens <= 32768 && n_tokens % ggml_sycl_gdn_chunk::B == 0 &&
        (arch == gpu_arch::intel_gpu_ptl_h || arch == gpu_arch::intel_gpu_ptl_u)) {
        bool aligned = reinterpret_cast<uintptr_t>(dst->data) % 64 == 0;
        for (const ggml_tensor * input : { qkv, state }) {
            aligned = aligned && reinterpret_cast<uintptr_t>(input->data) % 64 == 0;
        }
        if (aligned) {
            ggml_sycl_gdn_chunk::launch(ctx, dst);
            GGML_SYCL_DEBUG("Fused GDN ESIMD chunk: B=%d T=%lld H=%lld\n", ggml_sycl_gdn_chunk::B, (long long) n_tokens, (long long) H);
            return true;
        }
    }
    if (state->ne[0] == 128 && n_tokens <= 8 && (arch == gpu_arch::intel_gpu_ptl_h || arch == gpu_arch::intel_gpu_ptl_u)) {
        return ggml_sycl_gdn_config::dispatch(ctx, state->ne[0], [&](auto config) {
            using Config      = decltype(config);
            const auto launch = [&](auto tile) {
                ggml_sycl_fused_gdn::launch<Config::head_dim, decltype(tile)::value, Config::grf, true>((const float *) qkv->data, (const float *) state->data, nullptr, nullptr, nullptr, nullptr, (float *) dst->data, state_out, H, H_k,
                                                                                                        n_tokens, K, ctx.stream(), (const float *) alpha->data, (const float *) beta->data, (const float *) dt->data,
                                                                                                        (const float *) state_scale->data, eps, rms_norm);
            };
            if (H >= Config::wide_heads) {
                launch(std::integral_constant<int, Config::bv_decode>{});
            } else {
                launch(std::integral_constant<int, Config::bv_small>{});
            }
            return true;
        });
    }
    const size_t qk_params = (size_t) n_tokens * H_k;
    const size_t hv_params = (size_t) n_tokens * H;
    ggml_sycl_pool_alloc<float> prepared(ctx.pool(), 2 * qk_params + 2 * hv_params);
    float * q_inv  = prepared.get();
    float * k_inv  = q_inv + qk_params;
    float * gates  = k_inv + qk_params;
    float * betas  = gates + hv_params;

    return ggml_sycl_gdn_config::dispatch(ctx, state->ne[0], [&](auto config) {
        using Config = decltype(config);
        ggml_sycl_fused_gdn::prepare<Config::head_dim, Config::grf>((const float *) qkv->data, (const float *) alpha->data, (const float *) beta->data, (const float *) dt->data, (const float *) state_scale->data, q_inv, k_inv, gates, betas,
                                                                    H, H_k, n_tokens, eps, rms_norm, ctx.stream());

        const auto launch = [&](auto tile) {
            ggml_sycl_fused_gdn::launch<Config::head_dim, decltype(tile)::value, Config::grf>((const float *) qkv->data, (const float *) state->data, q_inv, k_inv, gates, betas, (float *) dst->data, state_out, H, H_k, n_tokens, K,
                                                                                              ctx.stream());
        };
        if (H >= Config::wide_heads && n_tokens >= Config::prefill_tokens) {
            launch(std::integral_constant<int, Config::bv_prefill>{});
        } else if (H >= Config::wide_heads) {
            launch(std::integral_constant<int, Config::bv_decode>{});
        } else {
            launch(std::integral_constant<int, Config::bv_small>{});
        }
        return true;
    });
}
