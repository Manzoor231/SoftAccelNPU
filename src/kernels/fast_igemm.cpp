// Packed integer GEMM with vpmaddwd. See include/softaccelnpu/fastgemm.h.
//
// vpmaddwd multiplies 16 pairs of int16 and adds adjacent products into 8
// int32 lanes: lane j gets a[2p] * b[2p][j] + a[2p+1] * b[2p+1][j]. Packing
// B so that rows 2p and 2p+1 of each column sit next to each other, and A so
// that a[2p], a[2p+1] form one int32 to broadcast, gives 16 multiply-adds per
// instruction with no saturation (the old kernel used vpmulld: 8 per
// instruction, 10-cycle latency on Zen 2).
//
// Exactness: every int32 add here wraps modulo 2^32. Addition and
// multiplication modulo 2^32 are ring operations, so the final value equals
// the true integer result modulo 2^32, which is the true result whenever it
// fits in int32. The one vpmaddwd overflow case (-32768 * -32768 twice)
// yields 0x80000000, which is also correct modulo 2^32.

#include "softaccelnpu/fastgemm.h"
#include "softaccelnpu/thread_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace softaccelnpu {
namespace fast {
namespace {

constexpr size_t MR = 6;
constexpr size_t NR = 16;
constexpr size_t KCP = 256;  // K block in pairs (512 values of K)
constexpr size_t MC = 144;
constexpr size_t NC = 3072;

inline int32_t wrap_add(int32_t a, int32_t b) {
    return static_cast<int32_t>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b));
}

// Packs rows [0, mc) and K range [k0, k0 + kc) of A. Panel layout: one int32
// per (pair, row) holding (uint16)a[2p] | a[2p+1] << 16.
template <typename T>
void pack_a(size_t mc, size_t kc, const T* A, size_t lda, int32_t* Ap) {
    const size_t pairs = (kc + 1) / 2;
    for (size_t p0 = 0; p0 < mc; p0 += MR) {
        int32_t* dst = Ap + (p0 / MR) * MR * pairs;
        for (size_t i = 0; i < MR; ++i) {
            if (p0 + i >= mc) {
                for (size_t p = 0; p < pairs; ++p) dst[p * MR + i] = 0;
                continue;
            }
            const T* row = A + (p0 + i) * lda;
            for (size_t p = 0; p < pairs; ++p) {
                const int16_t lo = static_cast<int16_t>(row[2 * p]);
                const int16_t hi = (2 * p + 1 < kc) ? static_cast<int16_t>(row[2 * p + 1]) : int16_t{0};
                dst[p * MR + i] = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint16_t>(lo)) |
                                                       (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16));
            }
        }
    }
}

// Packs one 16-column panel: dst[p * 32 + 2 * j + t] = B[2p + t][j].
template <typename T>
void pack_b_panel(size_t kc, size_t nr, const T* B, size_t ldb, int16_t* dst) {
    const size_t pairs = (kc + 1) / 2;
    for (size_t p = 0; p < pairs; ++p) {
        const T* r0 = B + (2 * p) * ldb;
        const T* r1 = (2 * p + 1 < kc) ? B + (2 * p + 1) * ldb : nullptr;
        int16_t* d = dst + p * 2 * NR;
        size_t j = 0;
        for (; j < nr; ++j) {
            d[2 * j] = static_cast<int16_t>(r0[j]);
            d[2 * j + 1] = r1 ? static_cast<int16_t>(r1[j]) : int16_t{0};
        }
        for (; j < NR; ++j) d[2 * j] = d[2 * j + 1] = 0;
    }
}

void kernel_6x16(size_t pairs, const int32_t* Ap, const int16_t* Bp, int32_t* C, size_t ldc,
                 size_t mr, size_t nr, bool add) {
    __m256i c[MR][2];
    for (size_t i = 0; i < MR; ++i) c[i][0] = c[i][1] = _mm256_setzero_si256();
    for (size_t p = 0; p < pairs; ++p) {
        // Pairs for columns 0..3 | 8..11 and 4..7 | 12..15 after unpacking
        // would cost shuffles, so the packed panel stores columns 0..7 in the
        // first 16 int16 and 8..15 in the next 16, already pair-interleaved.
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Bp + p * 2 * NR));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Bp + p * 2 * NR + NR));
        const int32_t* a = Ap + p * MR;
        for (size_t i = 0; i < MR; ++i) {
            const __m256i av = _mm256_set1_epi32(a[i]);
            c[i][0] = _mm256_add_epi32(c[i][0], _mm256_madd_epi16(av, b0));
            c[i][1] = _mm256_add_epi32(c[i][1], _mm256_madd_epi16(av, b1));
        }
    }
    if (mr == MR && nr == NR) {
        for (size_t i = 0; i < MR; ++i) {
            __m256i* dst = reinterpret_cast<__m256i*>(C + i * ldc);
            __m256i r0 = c[i][0], r1 = c[i][1];
            if (add) {
                r0 = _mm256_add_epi32(r0, _mm256_loadu_si256(dst));
                r1 = _mm256_add_epi32(r1, _mm256_loadu_si256(dst + 1));
            }
            _mm256_storeu_si256(dst, r0);
            _mm256_storeu_si256(dst + 1, r1);
        }
        return;
    }
    alignas(32) int32_t tmp[MR * NR];
    for (size_t i = 0; i < MR; ++i) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp + i * NR), c[i][0]);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp + i * NR + 8), c[i][1]);
    }
    for (size_t i = 0; i < mr; ++i)
        for (size_t j = 0; j < nr; ++j)
            C[i * ldc + j] = add ? wrap_add(C[i * ldc + j], tmp[i * NR + j]) : tmp[i * NR + j];
}

template <typename T>
void igemm_impl(size_t M, size_t N, size_t K, const T* A, size_t lda, const T* B, size_t ldb,
                int32_t* C, size_t ldc, bool accumulate) {
    if (M == 0 || N == 0) return;
    if (K == 0) {
        if (!accumulate)
            for (size_t i = 0; i < M; ++i) std::fill(C + i * ldc, C + i * ldc + N, 0);
        return;
    }
    ThreadPool& pool = get_thread_pool();
    const size_t threads = std::max<size_t>(1, pool.num_threads());
    const size_t KC = 2 * KCP;
    std::vector<int16_t> Bp(((std::min(N, NC) + NR - 1) / NR) * 2 * NR * KCP);

    for (size_t jc = 0; jc < N; jc += NC) {
        const size_t nc = std::min(NC, N - jc);
        const size_t npanels = (nc + NR - 1) / NR;
        for (size_t pc = 0; pc < K; pc += KC) {
            const size_t kc = std::min(KC, K - pc);
            const size_t pairs = (kc + 1) / 2;
            const bool add = accumulate || pc > 0;
            int16_t* bp = Bp.data();
            pool.parallel_for(0, npanels, [&](size_t q0, size_t q1) {
                for (size_t q = q0; q < q1; ++q)
                    pack_b_panel(kc, std::min(NR, nc - q * NR), B + pc * ldb + jc + q * NR, ldb,
                                 bp + q * 2 * NR * pairs);
            });
            const size_t mpanels = (M + MR - 1) / MR;
            if (mpanels >= threads) {
                pool.parallel_for(0, mpanels, [&](size_t p0, size_t p1) {
                    std::vector<int32_t> Ap(MC * pairs);
                    for (size_t ic = p0 * MR; ic < std::min(M, p1 * MR); ic += MC) {
                        const size_t mc = std::min({MC, M - ic, p1 * MR - ic});
                        pack_a(mc, kc, A + ic * lda + pc, lda, Ap.data());
                        for (size_t q = 0; q < npanels; ++q) {
                            const size_t nr = std::min(NR, nc - q * NR);
                            for (size_t p = 0; p < mc; p += MR)
                                kernel_6x16(pairs, Ap.data() + (p / MR) * MR * pairs, bp + q * 2 * NR * pairs,
                                            C + (ic + p) * ldc + jc + q * NR, ldc, std::min(MR, mc - p), nr, add);
                        }
                    }
                });
            } else {
                std::vector<int32_t> Ap(mpanels * MR * pairs);
                pack_a(M, kc, A + pc, lda, Ap.data());
                pool.parallel_for(0, npanels, [&](size_t q0, size_t q1) {
                    for (size_t q = q0; q < q1; ++q) {
                        const size_t nr = std::min(NR, nc - q * NR);
                        for (size_t p = 0; p < M; p += MR)
                            kernel_6x16(pairs, Ap.data() + (p / MR) * MR * pairs, bp + q * 2 * NR * pairs,
                                        C + p * ldc + jc + q * NR, ldc, std::min(MR, M - p), nr, add);
                    }
                });
            }
        }
    }
}

}  // namespace

void igemm_s8(size_t M, size_t N, size_t K, const int8_t* A, size_t lda, const int8_t* B, size_t ldb,
              int32_t* C, size_t ldc, bool accumulate) {
    igemm_impl(M, N, K, A, lda, B, ldb, C, ldc, accumulate);
}

void igemm_s16(size_t M, size_t N, size_t K, const int16_t* A, size_t lda, const int16_t* B, size_t ldb,
               int32_t* C, size_t ldc, bool accumulate) {
    igemm_impl(M, N, K, A, lda, B, ldb, C, ldc, accumulate);
}

void igemm_s4(size_t M, size_t N, size_t K, const uint8_t* A_packed, const uint8_t* B_packed,
              int32_t* C, bool accumulate) {
    auto unpack = [](const uint8_t* src, size_t count) {
        std::vector<int8_t> out(count);
        for (size_t i = 0; i < count; ++i) {
            const uint8_t nib = (i & 1) ? (src[i / 2] >> 4) : (src[i / 2] & 0x0F);
            out[i] = static_cast<int8_t>(static_cast<int8_t>(nib << 4) >> 4);  // sign-extend 4 -> 8 bits
        }
        return out;
    };
    const std::vector<int8_t> A = unpack(A_packed, M * K);
    const std::vector<int8_t> B = unpack(B_packed, K * N);
    igemm_impl(M, N, K, A.data(), K, B.data(), N, C, N, accumulate);
}

}  // namespace fast
}  // namespace softaccelnpu
