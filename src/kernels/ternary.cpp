// Multiplication-free GEMM for ternary weights. See fastgemm.h.
//
// Weights are in {-1, 0, 1}, so x * w is x, 0 or -x. AVX2 has an
// instruction for exactly that: vpsignw returns x, 0 or -x per lane by the
// sign of the other operand. The kernel uses vpsignw and vpaddw only: no
// multiply instruction runs.
//
// Accumulation: |x| <= 128 for any int8 activation, so 255 signed terms sum
// to at most 128 * 255 = 32640 < 32767 and fit in int16. The kernel adds in
// int16 for blocks of 255 values of K, then widens once into int32.
//
// Storage: 5 ternary digits per byte in base 3 (3^5 = 243 <= 256), which is
// log2(3^5) / 5 = 1.585 bits of information stored in 1.6 bits per weight.
// Decoding is one table lookup per byte.

#include "softaccelnpu/fastgemm.h"
#include "softaccelnpu/thread_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <vector>

namespace softaccelnpu {
namespace fast {
namespace {

constexpr size_t MR = 6;
constexpr size_t NR = 32;   // two vectors of 16 int16
constexpr size_t KB = 255;  // int16 accumulation block, see the bound above

// trans == false: W is K x N row-major. trans == true: W is N x K row-major
// (the product is then X * W^T), so callers need no transposed copy.
void pack_b(size_t K, size_t N, const int8_t* W, size_t ldw, size_t q, int16_t* dst, bool trans) {
    const size_t n0 = q * NR, nr = std::min(NR, N - n0);
    if (!trans) {
        for (size_t k = 0; k < K; ++k) {
            size_t j = 0;
            for (; j < nr; ++j) dst[k * NR + j] = W[k * ldw + n0 + j];
            for (; j < NR; ++j) dst[k * NR + j] = 0;
        }
        return;
    }
    for (size_t k = 0; k < K; ++k)
        for (size_t j = nr; j < NR; ++j) dst[k * NR + j] = 0;
    for (size_t j = 0; j < nr; ++j) {
        const int8_t* row = W + (n0 + j) * ldw;
        for (size_t k = 0; k < K; ++k) dst[k * NR + j] = row[k];
    }
}

// C[0:mr, 0:nr] += A[0:mr, k0:k0+kc] * W[k0:k0+kc, panel], kc <= KB.
void kernel(size_t kc, const int16_t* Ap, const int16_t* Bp, int32_t* C, size_t ldc, size_t mr, size_t nr) {
    __m256i acc[MR][2];
    for (size_t i = 0; i < MR; ++i) acc[i][0] = acc[i][1] = _mm256_setzero_si256();
    for (size_t k = 0; k < kc; ++k) {
        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Bp + k * NR));
        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Bp + k * NR + 16));
        for (size_t i = 0; i < MR; ++i) {
            const __m256i x = _mm256_set1_epi16(Ap[k * MR + i]);
            acc[i][0] = _mm256_add_epi16(acc[i][0], _mm256_sign_epi16(x, w0));
            acc[i][1] = _mm256_add_epi16(acc[i][1], _mm256_sign_epi16(x, w1));
        }
    }
    alignas(32) int16_t tmp[MR][NR];
    for (size_t i = 0; i < MR; ++i) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp[i]), acc[i][0]);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp[i] + 16), acc[i][1]);
    }
    for (size_t i = 0; i < mr; ++i)
        for (size_t j = 0; j < nr; ++j) C[i * ldc + j] += tmp[i][j];
}

const std::array<std::array<int8_t, 5>, 243>& base3_table() {
    static const auto table = [] {
        std::array<std::array<int8_t, 5>, 243> t{};
        for (int b = 0; b < 243; ++b) {
            int v = b;
            for (int i = 0; i < 5; ++i) {
                t[b][i] = static_cast<int8_t>(v % 3 - 1);
                v /= 3;
            }
        }
        return t;
    }();
    return table;
}

}  // namespace

namespace {

void gemm_ternary_impl(size_t M, size_t N, size_t K, const int8_t* X, size_t ldx, const int8_t* W, size_t ldw,
                       int32_t* C, size_t ldc, bool trans) {
    for (size_t i = 0; i < M; ++i) std::fill(C + i * ldc, C + i * ldc + N, 0);
    if (M == 0 || N == 0 || K == 0) return;
    const size_t panels = (N + NR - 1) / NR, mpanels = (M + MR - 1) / MR;
    std::vector<int16_t> Bp(panels * NR * K);
    // Below about 2M multiply-adds one core finishes before the pool wakes.
    const bool threaded = M * N * K >= (size_t{1} << 21);
    parallel_for_if(threaded, panels, [&](size_t q0, size_t q1) {
        for (size_t q = q0; q < q1; ++q) pack_b(K, N, W, ldw, q, Bp.data() + q * NR * K, trans);
    });
    auto run = [&](size_t p0, size_t p1, size_t q0, size_t q1) {
        std::vector<int16_t> Ap(MR * KB);
        for (size_t p = p0; p < p1; ++p) {
            const size_t m0 = p * MR, mr = std::min(MR, M - m0);
            for (size_t k0 = 0; k0 < K; k0 += KB) {
                const size_t kc = std::min(KB, K - k0);
                for (size_t k = 0; k < kc; ++k)
                    for (size_t i = 0; i < MR; ++i) Ap[k * MR + i] = i < mr ? X[(m0 + i) * ldx + k0 + k] : 0;
                for (size_t q = q0; q < q1; ++q)
                    kernel(kc, Ap.data(), Bp.data() + q * NR * K + k0 * NR, C + m0 * ldc + q * NR, ldc, mr,
                           std::min(NR, N - q * NR));
            }
        }
    };
    if (!threaded)
        run(0, mpanels, 0, panels);
    else if (mpanels >= get_thread_pool().num_threads())
        get_thread_pool().parallel_for(0, mpanels, [&](size_t p0, size_t p1) { run(p0, p1, 0, panels); });
    else
        get_thread_pool().parallel_for(0, panels, [&](size_t q0, size_t q1) { run(0, mpanels, q0, q1); });
}

}  // namespace

void gemm_ternary(size_t M, size_t N, size_t K, const int8_t* X, size_t ldx, const int8_t* W, size_t ldw,
                  int32_t* C, size_t ldc) {
    gemm_ternary_impl(M, N, K, X, ldx, W, ldw, C, ldc, false);
}

void gemm_ternary_bt(size_t M, size_t N, size_t K, const int8_t* X, size_t ldx, const int8_t* Wt, size_t ldwt,
                     int32_t* C, size_t ldc) {
    gemm_ternary_impl(M, N, K, X, ldx, Wt, ldwt, C, ldc, true);
}

std::vector<uint8_t> pack_ternary_base3(const int8_t* w, size_t count) {
    std::vector<uint8_t> out((count + 4) / 5, 0);
    for (size_t i = 0; i < count; i += 5) {
        int b = 0, p = 1;
        for (size_t j = 0; j < 5; ++j) {
            const int t = i + j < count ? w[i + j] + 1 : 1;  // padding stores digit 0, the value 0
            b += t * p;
            p *= 3;
        }
        out[i / 5] = static_cast<uint8_t>(b);
    }
    return out;
}

void unpack_ternary_base3(const uint8_t* packed, size_t count, int8_t* w) {
    const auto& table = base3_table();
    for (size_t i = 0; i < count; i += 5) {
        const auto& digits = table[packed[i / 5]];
        for (size_t j = 0; j < 5 && i + j < count; ++j) w[i + j] = digits[j];
    }
}

}  // namespace fast
}  // namespace softaccelnpu
