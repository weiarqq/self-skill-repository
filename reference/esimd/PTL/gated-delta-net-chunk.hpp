#pragma once

#include "common.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace ggml_sycl_gdn_chunk {

using namespace sycl::ext::intel::esimd;
using bf16    = sycl::ext::oneapi::bfloat16;
namespace xmx = sycl::ext::intel::esimd::xmx;

constexpr int D = 128;
constexpr int B = 16;
constexpr int V = 16;

// B390 complete-Op measurements show a repeatable gain from three chunks.
constexpr int MIN_TOKENS = 48;

struct packed_b {
    simd<bf16, 256> hi;
    simd<bf16, 256> lo;
};

// Store high/residual operands once; state and public outputs remain F32.
template <int N> ESIMD_INLINE simd<uint32_t, N> pack_a_storage(simd<float, N> src) {
    const simd<bf16, N> hi = convert<bf16>(src);
    simd<bf16, 2 * N>   result;
    result.template select<N, 2>(0) = hi;
    result.template select<N, 2>(1) = convert<bf16>(src - convert<float>(hi));
    return result.template bit_cast_view<uint32_t>();
}

ESIMD_INLINE simd<bf16, 256> vnni(simd<bf16, 256> src) {
    simd<bf16, 256> dst;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        dst.select<16, 2>(k * 32)     = src.select<16, 1>(k * 32);
        dst.select<16, 2>(k * 32 + 1) = src.select<16, 1>(k * 32 + 16);
    }
    return dst;
}

ESIMD_INLINE packed_b pack_b(simd<float, 256> src) {
    const simd<bf16, 256> hi = convert<bf16>(src);
    return { vnni(hi), vnni(convert<bf16>(src - convert<float>(hi))) };
}

ESIMD_INLINE simd<float, 128> mma(simd<float, 128> acc, simd<float, 128> a, const packed_b & b) {
    const simd<bf16, 128> hi = convert<bf16>(a);
    const simd<bf16, 128> lo = convert<bf16>(a - convert<float>(hi));
    acc                      = xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b.lo, hi);
    acc                      = xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b.hi, lo);
    return xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b.hi, hi);
}

ESIMD_INLINE simd<float, 128> mma_packed(simd<float, 128> acc, simd<uint32_t, 128> a, const packed_b & b) {
    simd<bf16, 256>       parts = a.bit_cast_view<bf16>();
    const simd<bf16, 128> hi    = parts.select<128, 2>(0);
    const simd<bf16, 128> lo    = parts.select<128, 2>(1);
    acc                         = xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b.lo, hi);
    acc                         = xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b.hi, lo);
    return xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b.hi, hi);
}

ESIMD_INLINE simd<uint32_t, 128> packed_rows(const float * p, int pitch, int height, int x, int y) {
    return load_2d<uint32_t, 16, 8>((uint32_t *) p, pitch * sizeof(uint32_t) - 1, height - 1, pitch * sizeof(uint32_t) - 1, x, y);
}

ESIMD_INLINE simd<float, 128> rows(const float * p, int pitch, int height, int x, int y) {
    return load_2d<float, 16, 8>(const_cast<float *>(p), pitch * sizeof(float) - 1, height - 1, pitch * sizeof(float) - 1, x, y);
}

ESIMD_INLINE simd<float, 256> transposed(const float * p, int pitch, int height, int x, int y) {
    simd<float, 256> result;
    result.select<128, 1>(0)   = load_2d<float, 8, 16, 1, true>(const_cast<float *>(p), pitch * sizeof(float) - 1, height - 1, pitch * sizeof(float) - 1, x, y);
    result.select<128, 1>(128) = load_2d<float, 8, 16, 1, true>(const_cast<float *>(p), pitch * sizeof(float) - 1, height - 1, pitch * sizeof(float) - 1, x + 8, y);
    return result;
}

inline void launch(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const int H  = dst->src[3]->ne[2];
    const int HK = ggml_get_op_params_i32(dst, 0);
    const int T  = dst->src[0]->ne[1];

    const float eps = ggml_get_op_params_f32(dst, 2);
    const bool  rms_norm = ggml_get_op_params_i32(dst, 3) != 0;

    const float * raw     = (const float *) dst->src[0]->data;
    const float * alpha   = (const float *) dst->src[1]->data;
    const float * beta    = (const float *) dst->src[2]->data;
    const float * initial = (const float *) dst->src[3]->data;
    const float * dt      = (const float *) dst->src[4]->data;
    const float * scale   = (const float *) dst->src[5]->data;

    float * output      = (float *) dst->data;
    float * final_state = output + size_t(T) * H * D;

    const int stride = (2 * HK + H) * D;
    const int chunks = T / B;

    const size_t qk_size   = size_t(HK) * T * D;
    const size_t hv_size   = size_t(H) * T * D;
    const size_t gram_size = size_t(H) * T * B;
    const size_t gate_size = size_t(H) * T;

    ggml_sycl_pool_alloc<float> scratch(ctx.pool(), 2 * qk_size + 2 * hv_size + 2 * gram_size + 3 * gate_size);

    float * q          = scratch.get();
    float * k          = q + qk_size;
    float * w          = k + qk_size;
    float * u          = w + hv_size;
    float * l          = u + hv_size;
    float * c          = l + gram_size;
    float * g          = c + gram_size;
    float * b          = g + gate_size;
    float * cumulative = b + gate_size;

    auto stream = ctx.stream();

    const sycl::ext::oneapi::experimental::properties props{ sycl::ext::intel::experimental::grf_size<256> };

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::range<1>(size_t(T) * H), props, [=](sycl::id<1> id) [[intel::sycl_explicit_simd]] {
            const int t = id[0] / H;
            const int h = id[0] % H;
            if (h < HK) {
                simd<float, D> qr = block_load<float, D>(raw + t * stride + h * D, overaligned_tag<16>{});
                simd<float, D> kr = block_load<float, D>(raw + t * stride + (HK + h) * D, overaligned_tag<16>{});
                const float    qn = sqrt(reduce<float>(qr * qr, std::plus<>{}) + (rms_norm ? eps : 0.0f));
                const float    kn = sqrt(reduce<float>(kr * kr, std::plus<>{}) + (rms_norm ? eps : 0.0f));
                qr *= 1.0f / (rms_norm || qn > eps ? qn : eps);
                kr *= 1.0f / (rms_norm || kn > eps ? kn : eps);
                block_store<uint32_t, D>((uint32_t *) (q + (h * T + t) * D), pack_a_storage(qr), overaligned_tag<16>{});
                block_store<float, D>(k + (h * T + t) * D, kr, overaligned_tag<16>{});
            }
            const float av = alpha[t * H + h] + dt[h];
            g[h * T + t]   = scale[h] * (av > 20.0f ? av : sycl::log1p(exp(av)));
            b[h * T + t]   = 1.0f / (1.0f + exp(-beta[t * H + h]));
        });
    });

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::range<1>(size_t(H) * chunks * (B / 8) * (B / 16)), props, [=](sycl::id<1> id) [[intel::sycl_explicit_simd]] {
            const int        n  = id[0] % (B / 16) * 16;
            const int        m  = id[0] / (B / 16) % (B / 8) * 8;
            const int        hc = id[0] / ((B / 16) * (B / 8));
            const int        h  = hc / chunks;
            const int        t0 = hc % chunks * B;
            const float *    kh = k + (h % HK) * T * D;
            const float *    qh = q + (h % HK) * T * D;
            simd<float, 128> kk = 0.0f, qk = 0.0f;
#pragma unroll
            for (int d = 0; d < D; d += 16) {
                const packed_b kb = pack_b(transposed(kh, D, T, d, t0 + n));
                kk                = mma(kk, rows(kh, D, T, d, t0 + m), kb);
                qk                = mma_packed(qk, packed_rows(qh, D, T, d, t0 + m), kb);
            }
            simd<float, B> gs  = block_load<float, B>(g + h * T + t0, overaligned_tag<16>{});
            float          sum = 0.0f;
#pragma unroll
            for (int t = 0; t < B; ++t) {
                sum += gs[t];
                gs[t] = sum;
            }
            if (m == 0 && n == 0) {
                block_store<float, B>(cumulative + h * T + t0, gs, overaligned_tag<16>{});
            }
            const simd<float, 16> gj = gs.select<16, 1>(n);
            const simd<int, 16>   column(n, 1);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const auto      mask       = column <= m + i;
                simd<float, 16> difference = float(gs[m + i]) - gj;
                difference.merge(0.0f, !mask);
                const simd<float, 16> decay = exp(difference);
                simd<float, 16>       cv    = qk.select<16, 1>(i * 16) * decay;
                simd<float, 16>       lv    = kk.select<16, 1>(i * 16) * decay * b[h * T + t0 + m + i];
                cv.merge(0.0f, !mask);
                lv.merge(0.0f, column >= m + i);
                block_store<float, 16>(c + hc * B * B + (m + i) * B + n, cv, overaligned_tag<16>{});
                block_store<float, 16>(l + hc * B * B + (m + i) * B + n, lv, overaligned_tag<16>{});
            }
        });
    });

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::range<1>(size_t(H) * chunks * (D / V)), props, [=](sycl::id<1> id) [[intel::sycl_explicit_simd]] {
            const int            d0 = id[0] % (D / V) * V;
            const int            hc = id[0] / (D / V);
            const int            h  = hc / chunks;
            const int            t0 = hc % chunks * B;
            simd<float, B * V>   ws = 0.0f, us = 0.0f;
            const simd<float, B> gates = exp(block_load<float, B>(cumulative + h * T + t0, overaligned_tag<16>{}));
            const simd<float, B> betas = block_load<float, B>(b + h * T + t0, overaligned_tag<16>{});
            for (int i = 0; i < B; ++i) {
                simd<float, V> wi = block_load<float, V>(k + ((h % HK) * T + t0 + i) * D + d0, overaligned_tag<16>{});
                simd<float, V> ui = block_load<float, V>(raw + (t0 + i) * stride + (2 * HK + h) * D + d0, overaligned_tag<16>{});
                wi *= betas[i] * gates[i];
                ui *= betas[i];
                const simd<float, B> row = block_load<float, B>(l + hc * B * B + i * B, overaligned_tag<16>{});
                for (int j = 0; j < i; ++j) {
                    wi -= ws.select<V, 1>(j * V) * row[j];
                    ui -= us.select<V, 1>(j * V) * row[j];
                }
                ws.select<V, 1>(i * V) = wi;
                us.select<V, 1>(i * V) = ui;
                block_store<uint32_t, V>((uint32_t *) (w + (h * T + t0 + i) * D + d0), pack_a_storage(wi), overaligned_tag<16>{});
                block_store<float, V>(u + (h * T + t0 + i) * D + d0, ui, overaligned_tag<16>{});
            }
        });
    });

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(size_t(H) * (D / V), 8), props, [=](sycl::nd_item<1> item) [[intel::sycl_explicit_simd]] {
            const int          h  = item.get_global_linear_id() / (D / V);
            const int          v0 = item.get_global_linear_id() % (D / V) * V;
            simd<float, V * D> state;
#pragma unroll
            for (int d = 0; d < D; d += 16) {
                state.select<256, 1>(d * V) = transposed(initial + h * D * D, D, D, d, v0);
            }
            const float * qh = q + (h % HK) * T * D;
            const float * kh = k + (h % HK) * T * D;
            const float * wh = w + h * T * D;
            const float * uh = u + h * T * D;
            for (int t0 = 0; t0 < T; t0 += B) {
                const simd<float, B> gs = block_load<float, B>(cumulative + h * T + t0, overaligned_tag<16>{});
                const simd<float, B> eg = exp(gs);
                simd<float, B * V>   residual;
                simd<float, B * V>   ws = 0.0f, qs = 0.0f;
#pragma unroll
                for (int d = 0; d < D; d += 16) {
                    const packed_b packed = pack_b(state.select<256, 1>(d * V));
#pragma unroll
                    for (int m = 0; m < B; m += 8) {
                        ws.select<128, 1>(m * V) = mma_packed(ws.select<128, 1>(m * V), packed_rows(wh, D, T, d, t0 + m), packed);
                        qs.select<128, 1>(m * V) = mma_packed(qs.select<128, 1>(m * V), packed_rows(qh, D, T, d, t0 + m), packed);
                    }
                }
#pragma unroll
                for (int i = 0; i < B; ++i) {
                    const simd<float, V> uv      = block_load<float, V>(uh + (t0 + i) * D + v0, overaligned_tag<16>{});
                    residual.select<V, 1>(i * V) = uv - ws.select<V, 1>(i * V);
                    const simd<float, V> out     = qs.select<V, 1>(i * V) * eg[i];
                    block_store<float, V>(output + ((t0 + i) * H + h) * D + v0, out, overaligned_tag<16>{});
                }
                const float * causal = c + (h * chunks + t0 / B) * B * B;
                packed_b      residual_b[B / 16];
#pragma unroll
                for (int j = 0; j < B; j += 16) {
                    residual_b[j / 16] = pack_b(residual.select<256, 1>(j * V));
                }
                for (int m = 0; m < B; m += 8) {
                    simd<float, 128> out = rows(output, H * D, T, h * D + v0, t0 + m);
#pragma unroll
                    for (int j = 0; j < B; j += 16) {
                        out = mma(out, rows(causal, B, B, j, m), residual_b[j / 16]);
                    }
                    out *= 1.0f / sycl::sqrt(float(D));
                    store_2d<float, 16, 8>(output, H * D * sizeof(float) - 1, T - 1, H * D * sizeof(float) - 1, h * D + v0, t0 + m, out);
                }
                const simd<float, B> decay = exp(gs[B - 1] - gs);
#pragma unroll
                for (int i = 0; i < B; ++i) {
                    residual.select<V, 1>(i * V) *= decay[i];
                }
#pragma unroll
                for (int j = 0; j < B; j += 16) {
                    residual_b[j / 16] = pack_b(residual.select<256, 1>(j * V));
                }
                state *= eg[B - 1];
#pragma unroll
                for (int d = 0; d < D; d += 8) {
                    simd<float, 128> update = state.select<128, 1>(d * V);
#pragma unroll
                    for (int t = 0; t < B; t += 16) {
                        const simd<float, 128> kt = load_2d<float, 8, 16, 1, true>(const_cast<float *>(kh), D * sizeof(float) - 1, T - 1, D * sizeof(float) - 1, d, t0 + t);
                        update                    = mma(update, kt, residual_b[t / 16]);
                    }
                    state.select<128, 1>(d * V) = update;
                }
            }
#pragma unroll
            for (int iv = 0; iv < V; ++iv) {
                block_store<float, D>(final_state + h * D * D + (v0 + iv) * D, state.select<D, V>(iv), overaligned_tag<16>{});
            }
        });
    });
}

}  // namespace ggml_sycl_gdn_chunk
