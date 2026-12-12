// Packed FP32 GEMM (BLIS loop order). See include/softaccelnpu/fastgemm.h.
//
// Why packing: the old gemm_tiled ran the 6x16 FMA kernel only when a tile
// was exactly 6x16 and fell back to a scalar triple loop otherwise. With
// 4 threads and M = 1024, each thread gets 256 rows, 256 = 42 * 6 + 4, so
// every thread ended in scalar code. It also read B with stride N inside the
// kernel. Packing copies A and B into zero-padded panels laid out in the
// order the kernel reads them, so every tile uses the vector kernel and
// every load is unit stride.

#include "softaccelnpu/fastgemm.h"
#include "softaccelnpu/thread_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>

namespace softaccelnpu {
namespace fast {
namespace {

constexpr size_t MR = 6;
constexpr size_t NR = 16;
// Cache blocking. Defaults: KC = 256 keeps one A panel (6 KB) and one B
// panel (16 KB) in L1/L2; MC = 144 rows of A (144 KB) fit a 512 KB L2;
// NC = 3072 columns of B (3 MB) sit in L3. npu_lab --group tune searches
// these values; set_sgemm_blocking changes them for the whole process.
std::atomic<size_t> g_kc{256}, g_mc{144}, g_nc{3072};

inline size_t round_up(size_t x, size_t m) { return (x + m - 1) / m * m; }

// Packs rows [0, mc) x cols [0, kc) of A into MR-row panels: panel p holds
// A[p*MR + i][k] at Ap[p * MR * kc + k * MR + i]. Rows past mc are zero.
void pack_a(size_t mc, size_t kc, const float* A, size_t lda, float* Ap) {
    for (size_t p = 0; p < mc; p += MR) {
        const size_t mr = std::min(MR, mc - p);
        float* dst = Ap + (p / MR) * MR * kc;
        for (size_t k = 0; k < kc; ++k) {
            size_t i = 0;
            for (; i < mr; ++i) dst[k * MR + i] = A[(p + i) * lda + k];
            for (; i < MR; ++i) dst[k * MR + i] = 0.0f;
        }
    }
}

// Packs NR-column panel q of B (kc rows). Columns past nc are zero.
void pack_b_panel(size_t kc, size_t nr, const float* B, size_t ldb, float* dst) {
    if (nr == NR) {
        for (size_t k = 0; k < kc; ++k) {
            _mm256_storeu_ps(dst + k * NR, _mm256_loadu_ps(B + k * ldb));
            _mm256_storeu_ps(dst + k * NR + 8, _mm256_loadu_ps(B + k * ldb + 8));
        }
        return;
    }
    for (size_t k = 0; k < kc; ++k) {
        size_t j = 0;
        for (; j < nr; ++j) dst[k * NR + j] = B[k * ldb + j];
        for (; j < NR; ++j) dst[k * NR + j] = 0.0f;
    }
}

// acc(6x16) = sum_k Ap[k] (x) Bp[k]; then C = acc or C += acc on the valid
// mr x nr corner.
void kernel_6x16(size_t kc, const float* Ap, const float* Bp, float* C, size_t ldc,
                 size_t mr, size_t nr, bool add) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
    for (size_t k = 0; k < kc; ++k) {
        const __m256 b0 = _mm256_loadu_ps(Bp + k * NR);
        const __m256 b1 = _mm256_loadu_ps(Bp + k * NR + 8);
        const float* a = Ap + k * MR;
        __m256 av;
        av = _mm256_broadcast_ss(a + 0); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(a + 1); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_broadcast_ss(a + 2); c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_broadcast_ss(a + 3); c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
        av = _mm256_broadcast_ss(a + 4); c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
        av = _mm256_broadcast_ss(a + 5); c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
    }
    const __m256 rows[MR][2] = {{c00, c01}, {c10, c11}, {c20, c21}, {c30, c31}, {c40, c41}, {c50, c51}};
    if (mr == MR && nr == NR) {
        for (size_t i = 0; i < MR; ++i) {
            float* c = C + i * ldc;
            __m256 r0 = rows[i][0], r1 = rows[i][1];
            if (add) {
                r0 = _mm256_add_ps(r0, _mm256_loadu_ps(c));
                r1 = _mm256_add_ps(r1, _mm256_loadu_ps(c + 8));
            }
            _mm256_storeu_ps(c, r0);
            _mm256_storeu_ps(c + 8, r1);
        }
        return;
    }
    alignas(32) float tmp[MR * NR];
    for (size_t i = 0; i < MR; ++i) {
        _mm256_store_ps(tmp + i * NR, rows[i][0]);
        _mm256_store_ps(tmp + i * NR + 8, rows[i][1]);
    }
    for (size_t i = 0; i < mr; ++i)
        for (size_t j = 0; j < nr; ++j)
            C[i * ldc + j] = add ? C[i * ldc + j] + tmp[i * NR + j] : tmp[i * NR + j];
}

// Runs f over [0, n) split across the pool, or inline when serial.
template <typename F>
void split(ThreadPool* pool, size_t n, const F& f) {
    if (pool) pool->parallel_for(0, n, f);
    else f(0, n);
}

// Few rows (LLM decode: 1 to 4 tokens): packing B would cost as much as the
// product, so stream B directly. Threads split N into 32-column chunks; each
// chunk of B (K x 32) is read once per row from cache.
void small_m(size_t M, size_t N, size_t K, const float* A, size_t lda, const float* B, size_t ldb,
             float* C, size_t ldc, bool accumulate, ThreadPool* pool) {
    const size_t chunks = (N + 31) / 32;
    split(pool, chunks, [&](size_t c0, size_t c1) {
        for (size_t c = c0; c < c1; ++c) {
            const size_t n0 = c * 32;
            for (size_t i = 0; i < M; ++i) {
                const float* a = A + i * lda;
                float* crow = C + i * ldc + n0;
                if (n0 + 32 <= N) {
                    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
                    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
                    for (size_t k = 0; k < K; ++k) {
                        const __m256 av = _mm256_set1_ps(a[k]);
                        const float* b = B + k * ldb + n0;
                        acc0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b), acc0);
                        acc1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b + 8), acc1);
                        acc2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b + 16), acc2);
                        acc3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b + 24), acc3);
                    }
                    if (accumulate) {
                        acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(crow));
                        acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(crow + 8));
                        acc2 = _mm256_add_ps(acc2, _mm256_loadu_ps(crow + 16));
                        acc3 = _mm256_add_ps(acc3, _mm256_loadu_ps(crow + 24));
                    }
                    _mm256_storeu_ps(crow, acc0);
                    _mm256_storeu_ps(crow + 8, acc1);
                    _mm256_storeu_ps(crow + 16, acc2);
                    _mm256_storeu_ps(crow + 24, acc3);
                } else {
                    for (size_t j = n0; j < N; ++j) {
                        float acc = 0.0f;
                        for (size_t k = 0; k < K; ++k) acc += a[k] * B[k * ldb + j];
                        C[i * ldc + j] = accumulate ? C[i * ldc + j] + acc : acc;
                    }
                }
            }
        }
    });
}

void sgemm_impl(size_t M, size_t N, size_t K, const float* A, size_t lda, const float* B, size_t ldb,
                float* C, size_t ldc, bool accumulate, ThreadPool* pool) {
    if (M == 0 || N == 0) return;
    if (K == 0) {
        if (!accumulate)
            for (size_t i = 0; i < M; ++i) std::fill(C + i * ldc, C + i * ldc + N, 0.0f);
        return;
    }
    if (M <= 4) {
        small_m(M, N, K, A, lda, B, ldb, C, ldc, accumulate, pool);
        return;
    }
    const size_t threads = pool ? std::max<size_t>(1, pool->num_threads()) : 1;
    const size_t KC = g_kc.load(), MC = g_mc.load(), NC = g_nc.load();
    std::vector<float> Bp(round_up(std::min(N, NC), NR) * KC);

    for (size_t jc = 0; jc < N; jc += NC) {
        const size_t nc = std::min(NC, N - jc);
        const size_t npanels = (nc + NR - 1) / NR;
        for (size_t pc = 0; pc < K; pc += KC) {
            const size_t kc = std::min(KC, K - pc);
            const bool add = accumulate || pc > 0;
            float* bp = Bp.data();
            split(pool, npanels, [&](size_t q0, size_t q1) {
                for (size_t q = q0; q < q1; ++q)
                    pack_b_panel(kc, std::min(NR, nc - q * NR), B + pc * ldb + jc + q * NR, ldb,
                                 bp + q * NR * kc);
            });

            const size_t mpanels = (M + MR - 1) / MR;
            if (mpanels >= threads || !pool) {
                // Split rows across threads; each thread packs its own A.
                split(pool, mpanels, [&](size_t p0, size_t p1) {
                    std::vector<float> Ap(MC * kc);
                    for (size_t ic = p0 * MR; ic < std::min(M, p1 * MR); ic += MC) {
                        const size_t mc = std::min({MC, M - ic, p1 * MR - ic});
                        pack_a(mc, kc, A + ic * lda + pc, lda, Ap.data());
                        for (size_t q = 0; q < npanels; ++q) {
                            const size_t nr = std::min(NR, nc - q * NR);
                            for (size_t p = 0; p < mc; p += MR)
                                kernel_6x16(kc, Ap.data() + (p / MR) * MR * kc, bp + q * NR * kc,
                                            C + (ic + p) * ldc + jc + q * NR, ldc,
                                            std::min(MR, mc - p), nr, add);
                        }
                    }
                });
            } else {
                // Few rows (for example a single token): pack all of A once,
                // split the B panels across threads.
                std::vector<float> Ap(round_up(M, MR) * kc);
                pack_a(M, kc, A + pc, lda, Ap.data());
                split(pool, npanels, [&](size_t q0, size_t q1) {
                    for (size_t q = q0; q < q1; ++q) {
                        const size_t nr = std::min(NR, nc - q * NR);
                        for (size_t p = 0; p < M; p += MR)
                            kernel_6x16(kc, Ap.data() + (p / MR) * MR * kc, bp + q * NR * kc,
                                        C + p * ldc + jc + q * NR, ldc, std::min(MR, M - p), nr, add);
                    }
                });
            }
        }
    }
}

}  // namespace

void sgemm(size_t M, size_t N, size_t K, const float* A, size_t lda, const float* B, size_t ldb,
           float* C, size_t ldc, bool accumulate) {
    sgemm_impl(M, N, K, A, lda, B, ldb, C, ldc, accumulate, &get_thread_pool());
}

SgemmBlocking get_sgemm_blocking() { return {g_mc.load(), g_kc.load(), g_nc.load()}; }

void set_sgemm_blocking(const SgemmBlocking& b) {
    g_mc = std::max<size_t>(MR, b.mc / MR * MR);
    g_kc = std::max<size_t>(1, b.kc);
    g_nc = std::max<size_t>(NR, b.nc / NR * NR);
}

void sgemm_serial(size_t M, size_t N, size_t K, const float* A, size_t lda, const float* B, size_t ldb,
                  float* C, size_t ldc, bool accumulate) {
    sgemm_impl(M, N, K, A, lda, B, ldb, C, ldc, accumulate, nullptr);
}

}  // namespace fast
}  // namespace softaccelnpu
