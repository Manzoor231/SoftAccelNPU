// Block-sparse GEMM with expander-graph masks. See include/softaccelnpu/fastgemm.h.
//
// Idea (Prabhu et al., "Deep Expander Networks", ECCV 2018; Vooturi, Varma,
// Kothapalli, "Ramanujan Bipartite Graph Products for Efficient Block Sparse
// Neural Networks", 2020): if a layer must be sparse, connect its inputs and
// outputs by a Ramanujan graph. Ramanujan graphs are the best possible
// spectral expanders, so every output still depends on many inputs and
// information mixes across layers in few steps. This file supplies the
// compute side: a block-sparse GEMM whose cost scales with the number of
// stored blocks, plus a check of the Ramanujan bound. Whether a model trained
// with such a mask keeps its accuracy is a training question this repo does
// not answer.

#include "softaccelnpu/fastgemm.h"
#include "softaccelnpu/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace softaccelnpu {
namespace fast {

BlockSparseMatrix make_block_sparse(const float* W, size_t K, size_t N, size_t block,
                                    const std::vector<uint8_t>& mask) {
    BlockSparseMatrix S;
    S.K = K;
    S.N = N;
    S.block = block;
    const size_t kb = K / block, nb = N / block;
    S.rows.resize(nb);
    S.values.resize(nb);
    for (size_t j = 0; j < nb; ++j) {
        for (size_t i = 0; i < kb; ++i) {
            if (!mask[i * nb + j]) continue;
            S.rows[j].push_back(static_cast<uint32_t>(i));
            for (size_t r = 0; r < block; ++r) {
                const float* src = W + (i * block + r) * N + j * block;
                S.values[j].insert(S.values[j].end(), src, src + block);
            }
        }
    }
    return S;
}

void sgemm_block_sparse(size_t M, const float* X, size_t ldx, const BlockSparseMatrix& W, float* Y, size_t ldy,
                        Schedule schedule) {
    const size_t b = W.block;
    const size_t nb = W.N / b;
    // Threads take whole block columns: each output block column is
    // independent, and a 64-wide GEMM is too small to split further.
    ThreadPool& pool = get_thread_pool();
    const size_t T = std::max<size_t>(1, pool.num_threads());
    std::vector<size_t> cost(nb);
    for (size_t j = 0; j < nb; ++j) cost[j] = W.rows[j].size() + 1;
    const auto assignment = partition_work(cost, T, schedule);
    pool.parallel_for(0, T, [&](size_t t0, size_t t1) {
        std::vector<float> gathered;
        for (size_t t = t0; t < t1; ++t)
        for (size_t j : assignment[t]) {
            const size_t nnz = W.rows[j].size();
            float* y = Y + j * b;
            if (nnz == 0) {
                for (size_t m = 0; m < M; ++m) std::fill(y + m * ldy, y + m * ldy + b, 0.0f);
                continue;
            }
            // Gather the input columns this block column reads into one
            // M x (nnz * b) matrix, then one dense GEMM. The gather costs
            // M * nnz * b, the GEMM M * nnz * b * b, so overhead is 1 / b.
            gathered.resize(M * nnz * b);
            for (size_t m = 0; m < M; ++m)
                for (size_t t = 0; t < nnz; ++t) {
                    const float* src = X + m * ldx + W.rows[j][t] * b;
                    std::copy(src, src + b, gathered.data() + m * nnz * b + t * b);
                }
            sgemm_serial(M, b, nnz * b, gathered.data(), nnz * b, W.values[j].data(), b, y, ldy, false);
        }
    });
}

std::vector<uint8_t> random_regular_bipartite_mask(size_t n, size_t d, uint32_t seed) {
    // Union of d random perfect matchings with no repeated edge. Shifted
    // copies of one matching would form a circulant, which expands poorly,
    // so each matching is drawn independently and redrawn on a collision.
    std::mt19937 rng(seed);
    std::vector<uint32_t> perm(n), relabel(n);
    std::iota(perm.begin(), perm.end(), 0u);
    std::iota(relabel.begin(), relabel.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::shuffle(relabel.begin(), relabel.end(), rng);
    std::vector<uint8_t> mask(n * n, 0);
    for (size_t s = 0; s < d && s < n; ++s) {
        for (int attempt = 0; attempt < 1000; ++attempt) {
            std::shuffle(perm.begin(), perm.end(), rng);
            bool clash = false;
            for (size_t i = 0; i < n && !clash; ++i) clash = mask[i * n + relabel[perm[i]]] != 0;
            if (!clash) break;
        }
        for (size_t i = 0; i < n; ++i) mask[i * n + relabel[perm[i]]] = 1;
    }
    return mask;
}

void sgemm_staircase(size_t M, const float* X, size_t ldx, const float* W, size_t ldw, size_t N,
                     const std::vector<uint32_t>& kprefix, size_t block, float* Y, size_t ldy, Schedule schedule) {
    const size_t nb = (N + block - 1) / block;
    ThreadPool& pool = get_thread_pool();
    const size_t T = std::max<size_t>(1, pool.num_threads());
    // Column block j costs kprefix[j]: the parts of the conjugate partition.
    std::vector<size_t> cost(nb);
    for (size_t j = 0; j < nb; ++j) cost[j] = kprefix[j] + 1;
    const auto assignment = partition_work(cost, T, schedule);
    pool.parallel_for(0, T, [&](size_t t0, size_t t1) {
        for (size_t t = t0; t < t1; ++t)
            for (size_t j : assignment[t]) {
                const size_t n0 = j * block, nw = std::min(block, N - n0);
                sgemm_serial(M, nw, kprefix[j], X, ldx, W + n0, ldw, Y + n0, ldy, false);
            }
    });
}

std::vector<uint32_t> conjugate_partition(const std::vector<uint32_t>& lam, size_t width) {
    std::vector<uint32_t> mu(width, 0);
    for (uint32_t part : lam)
        for (size_t j = 0; j < std::min<size_t>(part, width); ++j) ++mu[j];
    return mu;
}

std::vector<uint8_t> random_bernoulli_mask(size_t n, double p, uint32_t seed) {
    std::mt19937 rng(seed);
    std::bernoulli_distribution keep(p);
    std::vector<uint8_t> mask(n * n);
    for (auto& m : mask) m = keep(rng) ? 1 : 0;
    return mask;
}

double second_singular_value(const std::vector<uint8_t>& mask, size_t n, int iters) {
    // Power iteration on M^T M restricted to vectors orthogonal to all-ones
    // (the top singular vector when every row and column has degree d).
    std::mt19937 rng(7);
    std::normal_distribution<double> g;
    std::vector<double> v(n), u(n), w(n);
    for (double& x : v) x = g(rng);
    auto project = [&](std::vector<double>& x) {
        const double mean = std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(n);
        double norm = 0.0;
        for (double& e : x) { e -= mean; norm += e * e; }
        norm = std::sqrt(norm);
        for (double& e : x) e /= norm;
        return norm;
    };
    project(v);
    double sigma2 = 0.0;
    for (int it = 0; it < iters; ++it) {
        for (size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (size_t j = 0; j < n; ++j) if (mask[i * n + j]) s += v[j];
            u[i] = s;
        }
        for (size_t j = 0; j < n; ++j) w[j] = 0.0;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) if (mask[i * n + j]) w[j] += u[i];
        sigma2 = project(w);
        v.swap(w);
    }
    return std::sqrt(sigma2);
}

}  // namespace fast
}  // namespace softaccelnpu
