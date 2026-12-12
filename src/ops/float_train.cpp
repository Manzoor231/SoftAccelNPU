// FP32 baseline trainer on fast::sgemm, for comparison with the
// multiplication-free Trainer (mf_train.cpp). Same network, same batches
// (the same xorshift shuffle), He-normal initialization. Mirrors the float
// baselines of tools/multfree/run_compare.py: SGD with momentum 0.9, step
// 0.05 and hinge loss, or Adam (1e-3) with cross-entropy.

#include "softaccelnpu/mftrain.h"
#include "softaccelnpu/thread_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace softaccelnpu {
namespace mf {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

inline uint32_t xorshift32(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

// fast::sgemm, run on one core below about 2M multiply-adds where waking the
// thread pool costs more than it saves (the same cutoff the integer trainer's
// kernels use, so both trainers get the same threading rule).
void gemm(size_t M, size_t N, size_t K, const float* A, size_t lda, const float* B, size_t ldb, float* C,
          size_t ldc) {
    if (M * N * K >= (size_t{1} << 21))
        fast::sgemm(M, N, K, A, lda, B, ldb, C, ldc, false);
    else
        fast::sgemm_serial(M, N, K, A, lda, B, ldb, C, ldc, false);
}

void transpose(const std::vector<float>& A, size_t R, size_t Cc, std::vector<float>& AT) {
    AT.resize(R * Cc);
    for (size_t r = 0; r < R; ++r)
        for (size_t c = 0; c < Cc; ++c) AT[c * R + r] = A[r * Cc + c];
}

// Optimizer steps, vectorized and threaded with the same rule as the integer
// trainer's update, so neither side gets a faster update loop for free.
//
// Moments whose gradient is often zero only decay, and after about 600
// steps they reach the denormal range, where x86 float arithmetic takes
// microcode assists (Adam epochs on digits went from 6 to 12 ms). Moments
// below 1e-30 are set to zero instead; no update of any size depends on them.
constexpr float kTiny = 1e-30f;
inline __m256 flush_tiny(__m256 x) {
    const __m256 mag = _mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));
    return _mm256_and_ps(x, _mm256_cmp_ps(mag, _mm256_set1_ps(kTiny), _CMP_GE_OQ));
}
inline float flush_tiny(float x) { return std::fabs(x) < kTiny ? 0.0f : x; }

// Adam: m = 0.9 m + 0.1 g, v = 0.999 v + 0.001 g^2, w -= lr (m c1) / (sqrt(v c2) + 1e-8).
void adam_step(float* w, float* m, float* v, const float* g, size_t n, float lr, float c1, float c2) {
    parallel_for_if(n >= (size_t{1} << 16), n, [&](size_t i0, size_t i1) {
        const __m256 b1 = _mm256_set1_ps(0.9f), a1 = _mm256_set1_ps(0.1f);
        const __m256 b2 = _mm256_set1_ps(0.999f), a2 = _mm256_set1_ps(0.001f);
        const __m256 k1 = _mm256_set1_ps(c1), k2 = _mm256_set1_ps(c2), r = _mm256_set1_ps(lr);
        const __m256 eps = _mm256_set1_ps(1e-8f);
        size_t i = i0;
        for (; i + 8 <= i1; i += 8) {
            const __m256 gg = _mm256_loadu_ps(g + i);
            const __m256 mm =
                flush_tiny(_mm256_add_ps(_mm256_mul_ps(b1, _mm256_loadu_ps(m + i)), _mm256_mul_ps(a1, gg)));
            const __m256 vv = flush_tiny(
                _mm256_add_ps(_mm256_mul_ps(b2, _mm256_loadu_ps(v + i)), _mm256_mul_ps(_mm256_mul_ps(a2, gg), gg)));
            _mm256_storeu_ps(m + i, mm);
            _mm256_storeu_ps(v + i, vv);
            const __m256 den = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(vv, k2)), eps);
            const __m256 step = _mm256_div_ps(_mm256_mul_ps(r, _mm256_mul_ps(mm, k1)), den);
            _mm256_storeu_ps(w + i, _mm256_sub_ps(_mm256_loadu_ps(w + i), step));
        }
        for (; i < i1; ++i) {
            m[i] = flush_tiny(0.9f * m[i] + 0.1f * g[i]);
            v[i] = flush_tiny(0.999f * v[i] + 0.001f * g[i] * g[i]);
            w[i] -= lr * (m[i] * c1) / (std::sqrt(v[i] * c2) + 1e-8f);
        }
    });
}

// SGD with momentum: m = 0.9 m + g, w -= lr m.
void sgd_step(float* w, float* m, const float* g, size_t n, float lr) {
    parallel_for_if(n >= (size_t{1} << 16), n, [&](size_t i0, size_t i1) {
        const __m256 b = _mm256_set1_ps(0.9f), r = _mm256_set1_ps(lr);
        size_t i = i0;
        for (; i + 8 <= i1; i += 8) {
            const __m256 mm = flush_tiny(_mm256_add_ps(_mm256_mul_ps(b, _mm256_loadu_ps(m + i)), _mm256_loadu_ps(g + i)));
            _mm256_storeu_ps(m + i, mm);
            _mm256_storeu_ps(w + i, _mm256_sub_ps(_mm256_loadu_ps(w + i), _mm256_mul_ps(r, mm)));
        }
        for (; i < i1; ++i) {
            m[i] = flush_tiny(0.9f * m[i] + g[i]);
            w[i] -= lr * m[i];
        }
    });
}

}  // namespace

FloatTrainer::FloatTrainer(const FloatConfig& cfg, const Dataset& train) : cfg_(cfg) {
    if (cfg.sizes.size() < 2 || cfg.sizes.front() != train.d || cfg.sizes.back() != train.classes)
        throw std::invalid_argument("FloatTrainer: sizes must start with the feature count and end with the class count");
    if (!cfg_.adam && cfg_.lr == 1e-3f) cfg_.lr = 0.05f;
    std::mt19937 rng(static_cast<uint32_t>(cfg.seed));
    layers_.resize(cfg.sizes.size() - 1);
    for (size_t l = 0; l < layers_.size(); ++l) {
        Layer& ly = layers_[l];
        ly.I = cfg.sizes[l];
        ly.J = cfg.sizes[l + 1];
        std::normal_distribution<float> nd(0.0f, std::sqrt(2.0f / static_cast<float>(ly.I)));
        ly.W.resize(ly.I * ly.J);
        for (float& w : ly.W) w = nd(rng);
        ly.b.assign(ly.J, 0.0f);
        ly.m.assign(ly.W.size(), 0.0f);
        ly.v.assign(ly.W.size(), 0.0f);
    }
    shuffle_.resize(train.n);
    for (size_t i = 0; i < train.n; ++i) shuffle_[i] = static_cast<uint32_t>(i + 1) + static_cast<uint32_t>(cfg.seed);
    uint8_t mx = 1;
    for (uint8_t v : train.x) mx = std::max(mx, v);
    scale_ = 1.0f / static_cast<float>(mx);
}

void FloatTrainer::train_epoch(const Dataset& train) {
    const size_t n = train.n, d = train.d, nl = layers_.size(), C = train.classes;
    for (auto& s : shuffle_) s = xorshift32(s);
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return shuffle_[a] < shuffle_[b]; });
    std::vector<std::vector<float>> acts(nl + 1), pre(nl);
    std::vector<float> G, Gn, AT, GT, dXT, gW;
    const size_t batch = static_cast<size_t>(cfg_.batch);
    for (size_t start = 0; start < n; start += batch) {
        const size_t B = std::min(batch, n - start);
        auto t0 = Clock::now();
        acts[0].resize(B * d);
        for (size_t b = 0; b < B; ++b)
            for (size_t k = 0; k < d; ++k)
                acts[0][b * d + k] = static_cast<float>(train.x[static_cast<size_t>(order[start + b]) * d + k]) * scale_;
        for (size_t l = 0; l < nl; ++l) {
            Layer& ly = layers_[l];
            pre[l].resize(B * ly.J);
            gemm(B, ly.J, ly.I, acts[l].data(), ly.I, ly.W.data(), ly.J, pre[l].data(), ly.J);
            for (size_t b = 0; b < B; ++b)
                for (size_t j = 0; j < ly.J; ++j) pre[l][b * ly.J + j] += ly.b[j];
            if (l + 1 < nl) {
                acts[l + 1].resize(B * ly.J);
                for (size_t i = 0; i < acts[l + 1].size(); ++i) acts[l + 1][i] = std::max(pre[l][i], 0.0f);
            }
        }
        const std::vector<float>& out = pre[nl - 1];
        G.assign(B * C, 0.0f);
        const float inv = 1.0f / static_cast<float>(B);
        for (size_t b = 0; b < B; ++b) {
            const size_t y = train.y[order[start + b]];
            const float* o = out.data() + b * C;
            float* g = G.data() + b * C;
            if (cfg_.adam) {
                const float mx = *std::max_element(o, o + C);
                float sum = 0;
                for (size_t j = 0; j < C; ++j) sum += (g[j] = std::exp(o[j] - mx));
                for (size_t j = 0; j < C; ++j) g[j] = g[j] / sum * inv;
                g[y] -= inv;
            } else {
                size_t js = y == 0 ? 1 : 0;
                for (size_t j = 0; j < C; ++j)
                    if (j != y && o[j] > o[js]) js = j;
                if (o[js] + 1.0f > o[y]) {
                    g[js] = inv;
                    g[y] = -inv;
                }
            }
        }
        ++step_;
        for (size_t l = nl; l-- > 0;) {
            Layer& ly = layers_[l];
            transpose(acts[l], B, ly.I, AT);
            gW.resize(ly.I * ly.J);
            gemm(ly.I, ly.J, B, AT.data(), B, G.data(), ly.J, gW.data(), ly.J);
            std::vector<float> gb(ly.J, 0.0f);
            for (size_t b = 0; b < B; ++b)
                for (size_t j = 0; j < ly.J; ++j) gb[j] += G[b * ly.J + j];
            if (l > 0) {
                // dX = G W^T computed as (W G^T)^T: transposes only the small
                // B x J and I x B blocks, never the I x J weights.
                transpose(G, B, ly.J, GT);
                dXT.resize(ly.I * B);
                gemm(ly.I, B, ly.J, ly.W.data(), ly.J, GT.data(), B, dXT.data(), B);
                Gn.resize(B * ly.I);
                const std::vector<float>& z = pre[l - 1];
                for (size_t i = 0; i < ly.I; ++i)
                    for (size_t b = 0; b < B; ++b) Gn[b * ly.I + i] = z[b * ly.I + i] > 0 ? dXT[i * B + b] : 0.0f;
            }
            const float lr = cfg_.lr * lr_scale_;
            if (cfg_.adam) {
                const float c1 = 1.0f / (1.0f - std::pow(0.9f, static_cast<float>(step_)));
                const float c2 = 1.0f / (1.0f - std::pow(0.999f, static_cast<float>(step_)));
                adam_step(ly.W.data(), ly.m.data(), ly.v.data(), gW.data(), gW.size(), lr, c1, c2);
            } else {
                sgd_step(ly.W.data(), ly.m.data(), gW.data(), gW.size(), lr);
            }
            for (size_t j = 0; j < ly.J; ++j) ly.b[j] -= lr * gb[j];
            if (l > 0) G.swap(Gn);
        }
        gemm_ms_ += ms_since(t0);
    }
}

size_t FloatTrainer::count_correct(const Dataset& data) const {
    std::vector<float> a(data.n * data.d), z;
    for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(data.x[i]) * scale_;
    for (size_t l = 0; l < layers_.size(); ++l) {
        const Layer& ly = layers_[l];
        z.resize(data.n * ly.J);
        gemm(data.n, ly.J, ly.I, a.data(), ly.I, ly.W.data(), ly.J, z.data(), ly.J);
        for (size_t b = 0; b < data.n; ++b)
            for (size_t j = 0; j < ly.J; ++j) z[b * ly.J + j] += ly.b[j];
        if (l + 1 < layers_.size())
            for (float& v : z) v = std::max(v, 0.0f);
        a.swap(z);
    }
    size_t correct = 0;
    for (size_t b = 0; b < data.n; ++b) {
        const float* row = a.data() + b * data.classes;
        correct += static_cast<size_t>(std::max_element(row, row + data.classes) - row) == data.y[b];
    }
    return correct;
}

}  // namespace mf
}  // namespace softaccelnpu
