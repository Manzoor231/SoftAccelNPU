// Rogers-Ramanujan gap weights and their table-lookup GEMM. See fastgemm.h.
//
// Weight code. A group of 4 ternary weights (w0, w1, w2, w3) along K with no
// two neighbours nonzero is the non-adjacent form (NAF) of the integer
// u = w0 + 2 w1 + 4 w2 + 8 w3, and every u in [-10, 10] has exactly one NAF,
// so there are 21 such groups. NAF(-u) = -NAF(u), so a group is stored as
// |u| (0..10, 4 bits) and a sign bit: byte = |u| | sign << 4.
//
// Product. For 4 activations x0..x3 the table T[|u|] = sum of NAF(|u|)_i x_i
// has 11 entries (the other 5 of 16 are 0):
//   T[0] = 0        T[1] = x0       T[2] = x1       T[3] = x2 - x0
//   T[4] = x2       T[5] = x2 + x0  T[6] = x3 - x1  T[7] = x3 - x0
//   T[8] = x3       T[9] = x3 + x0  T[10] = x3 + x1
// Each entry is a signed sum of at most 2 activations, because a group has at
// most 2 nonzeros. With |x| <= 63 every entry fits in int8 (|T| <= 126).
// vpshufb looks up 32 columns in one instruction (the index is the low 4 bits
// of the code byte; bit 4 is ignored, bit 7 is 0). The sign comes from the
// same byte: shifting each 16-bit lane left by 3 moves bit 4 of both bytes to
// bit 7 (bits 5-7 are 0, so nothing crosses into the next byte), and vpsignb
// negates where bit 7 is set. Results are widened to int16 (even and odd
// columns by shifts) and added. No multiply instruction runs.
//
// Accumulation: each group adds at most 126 per lane, so 256 groups (1024
// values of K) sum to at most 32256 < 32767 in int16; then they go to int32.

#include "softaccelnpu/fastgemm.h"
#include "softaccelnpu/thread_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace softaccelnpu {
namespace fast {
namespace {

constexpr size_t NR = 32;      // columns per panel: one vpshufb
constexpr size_t MR = 4;       // rows per register block
constexpr size_t GB = 256;     // groups per int16 accumulation block (see bound above)
constexpr int kMaxAct = 63;

// NAF digits (w0..w3) of |u| for u = 0..10.
constexpr int8_t kNaf[11][4] = {
    {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0}, {-1, 0, 1, 0}, {0, 0, 1, 0}, {1, 0, 1, 0},
    {0, -1, 0, 1}, {-1, 0, 0, 1}, {0, 0, 0, 1}, {1, 0, 0, 1}, {0, 1, 0, 1},
};


template <size_t R>
void lut_block(size_t ng, const uint8_t* code, const int8_t* tab, size_t tab_stride, int32_t* C, size_t ldc,
               size_t nr) {
    __m256i ae[R], ao[R];
    for (size_t i = 0; i < R; ++i) ae[i] = ao[i] = _mm256_setzero_si256();
    for (size_t q = 0; q < ng; ++q) {
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code + q * NR));
        const __m256i s = _mm256_slli_epi16(c, 3);
        for (size_t i = 0; i < R; ++i) {
            const __m256i t = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(tab + i * tab_stride + q * 16)));
            const __m256i r = _mm256_sign_epi8(_mm256_shuffle_epi8(t, c), s);
            ae[i] = _mm256_add_epi16(ae[i], _mm256_srai_epi16(_mm256_slli_epi16(r, 8), 8));
            ao[i] = _mm256_add_epi16(ao[i], _mm256_srai_epi16(r, 8));
        }
    }
    alignas(32) int16_t te[16], to[16];
    for (size_t i = 0; i < R; ++i) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(te), ae[i]);
        _mm256_store_si256(reinterpret_cast<__m256i*>(to), ao[i]);
        int32_t* c = C + i * ldc;
        if (nr == NR) {
            for (size_t l = 0; l < 16; ++l) {
                c[2 * l] += te[l];
                c[2 * l + 1] += to[l];
            }
        } else {
            for (size_t l = 0; 2 * l < nr; ++l) {
                c[2 * l] += te[l];
                if (2 * l + 1 < nr) c[2 * l + 1] += to[l];
            }
        }
    }
}

void lut_rows(size_t rows, size_t ng, const uint8_t* code, const int8_t* tab, size_t tab_stride, int32_t* C,
              size_t ldc, size_t nr) {
    switch (rows) {
        case 4: lut_block<4>(ng, code, tab, tab_stride, C, ldc, nr); break;
        case 3: lut_block<3>(ng, code, tab, tab_stride, C, ldc, nr); break;
        case 2: lut_block<2>(ng, code, tab, tab_stride, C, ldc, nr); break;
        default: lut_block<1>(ng, code, tab, tab_stride, C, ldc, nr); break;
    }
}

}  // namespace

RRWeights pack_rr_weights(const int8_t* W, size_t K, size_t N, size_t ldw) {
    RRWeights P;
    P.K = K;
    P.N = N;
    P.G = (K + 3) / 4;
    P.Np = (N + NR - 1) / NR * NR;
    P.codes.assign(P.Np / NR * P.G * NR, 0);
    for (size_t n = 0; n < N; ++n) {
        const size_t panel = n / NR, j = n % NR;
        for (size_t q = 0; q < P.G; ++q) {
            int w[4] = {0, 0, 0, 0};
            for (size_t i = 0; i < 4 && 4 * q + i < K; ++i) {
                w[i] = W[(4 * q + i) * ldw + n];
                if (w[i] < -1 || w[i] > 1)
                    throw std::invalid_argument("pack_rr_weights: weight outside {-1, 0, 1}");
            }
            for (size_t i = 0; i < 3; ++i)
                if (w[i] != 0 && w[i + 1] != 0)
                    throw std::invalid_argument("pack_rr_weights: neighbouring nonzeros at k = " +
                                                std::to_string(4 * q + i) + ", n = " + std::to_string(n));
            const int u = w[0] + 2 * w[1] + 4 * w[2] + 8 * w[3];
            P.codes[(panel * P.G + q) * NR + j] = static_cast<uint8_t>(std::abs(u) | (u < 0 ? 16 : 0));
        }
    }
    return P;
}

void repack_rr_weights(const int8_t* W, size_t K, size_t N, size_t ldw, RRWeights& P) {
    P.K = K;
    P.N = N;
    P.G = (K + 3) / 4;
    P.Np = (N + NR - 1) / NR * NR;
    P.codes.assign(P.Np / NR * P.G * NR, 0);
    std::vector<int8_t> zero(N, 0);
    parallel_for_if(K * N >= (size_t{1} << 17), P.G, [&](size_t q0, size_t q1) {
    for (size_t q = q0; q < q1; ++q) {
        const int8_t* r[4];
        for (size_t i = 0; i < 4; ++i) r[i] = 4 * q + i < K ? W + (4 * q + i) * ldw : zero.data();
        for (size_t n0 = 0; n0 < N; n0 += NR) {
            uint8_t* dst = P.codes.data() + (n0 / NR * P.G + q) * NR;
            const size_t nn = std::min(NR, N - n0);
            for (size_t j = 0; j < nn; ++j) {
                // shifts on unsigned values: a left shift of a negative int is undefined in C++17
                const unsigned uu = static_cast<unsigned>(r[0][n0 + j]) + (static_cast<unsigned>(r[1][n0 + j]) << 1) +
                                    (static_cast<unsigned>(r[2][n0 + j]) << 2) + (static_cast<unsigned>(r[3][n0 + j]) << 3);
                const int u = static_cast<int>(uu);
                const int sm = u >> 31;  // -1 when negative
                dst[j] = static_cast<uint8_t>(((u ^ sm) - sm) | (sm & 16));
            }
        }
    }
    });
}

void unpack_rr_weights(const RRWeights& P, int8_t* W, size_t ldw) {
    for (size_t n = 0; n < P.N; ++n) {
        const size_t panel = n / NR, j = n % NR;
        for (size_t q = 0; q < P.G; ++q) {
            const uint8_t b = P.codes[(panel * P.G + q) * NR + j];
            const int mag = b & 15, neg = (b >> 4) & 1;
            for (size_t i = 0; i < 4 && 4 * q + i < P.K; ++i) {
                const int d = mag <= 10 ? kNaf[mag][i] : 0;
                W[(4 * q + i) * ldw + n] = static_cast<int8_t>(neg ? -d : d);
            }
        }
    }
}

void gemm_rr_lut(size_t M, const int8_t* X, size_t ldx, const RRWeights& W, int32_t* C, size_t ldc) {
    for (size_t i = 0; i < M; ++i) std::fill(C + i * ldc, C + i * ldc + W.N, 0);
    if (M == 0 || W.N == 0 || W.K == 0) return;
    for (size_t i = 0; i < M; ++i) {
        int bad = 0;
        const int8_t* x = X + i * ldx;
        for (size_t k = 0; k < W.K; ++k) bad |= (x[k] > kMaxAct) | (x[k] < -kMaxAct);
        if (bad) throw std::invalid_argument("gemm_rr_lut: activations must be in [-63, 63]");
    }
    const size_t G = W.G, stride = G * 16;
    std::vector<int8_t> tab(M * stride);
    // Below about 4M multiply-adds one core finishes before the pool wakes.
    const bool threaded = M * W.K * W.N >= (size_t{1} << 22);
    parallel_for_if(threaded, M, [&](size_t m0, size_t m1) {
        for (size_t m = m0; m < m1; ++m) {
            const int8_t* x = X + m * ldx;
            int8_t* t = tab.data() + m * stride;
            for (size_t q = 0; q < G; ++q, t += 16) {
                int v[4] = {0, 0, 0, 0};
                for (size_t i = 0; i < 4 && 4 * q + i < W.K; ++i) v[i] = x[4 * q + i];
                const int e[16] = {0, v[0], v[1], v[2] - v[0], v[2], v[2] + v[0], v[3] - v[1], v[3] - v[0],
                                   v[3], v[3] + v[0], v[3] + v[1], 0, 0, 0, 0, 0};
                for (int j = 0; j < 16; ++j) t[j] = static_cast<int8_t>(e[j]);
            }
        }
    });
    const size_t panels = W.Np / NR;
    parallel_for_if(threaded, panels, [&](size_t p0, size_t p1) {
        for (size_t g0 = 0; g0 < G; g0 += GB) {
            const size_t ng = std::min(GB, G - g0);
            for (size_t m0 = 0; m0 < M; m0 += MR) {
                const size_t rows = std::min(MR, M - m0);
                for (size_t p = p0; p < p1; ++p)
                    lut_rows(rows, ng, W.codes.data() + (p * G + g0) * NR, tab.data() + m0 * stride + g0 * 16,
                             stride, C + m0 * ldc + p * NR, ldc, std::min(NR, W.N - p * NR));
            }
        }
    });
}

namespace {

// Scalar DP for columns [n0, n1); the AVX2 path below does 8 columns at a time.
void project_rr_scalar(const int16_t* L, size_t K, size_t N, int thr, int8_t* W, size_t n0, size_t n1) {
    const size_t w = n1 - n0;
    std::vector<int32_t> take(w, 0), skip(w, 0);
    std::vector<uint8_t> from_take(K * w), state(w);
    for (size_t k = 0; k < K; ++k) {
        const int16_t* l = L + k * N + n0;
        uint8_t* ft = from_take.data() + k * w;
        for (size_t n = 0; n < w; ++n) {
            const int32_t a = std::abs(static_cast<int32_t>(l[n])) - thr;
            const int32_t c = a > 0 ? a : 0;
            const bool f = take[n] > skip[n];
            const int32_t nt = skip[n] + c;
            skip[n] = f ? take[n] : skip[n];
            take[n] = nt;
            ft[n] = f;
        }
    }
    for (size_t n = 0; n < w; ++n) state[n] = take[n] > skip[n];
    for (size_t k = K; k-- > 0;) {
        const int16_t* l = L + k * N + n0;
        const uint8_t* ft = from_take.data() + k * w;
        int8_t* out = W + k * N + n0;
        for (size_t n = 0; n < w; ++n) {
            out[n] = state[n] ? (l[n] > 0 ? 1 : -1) : 0;
            state[n] = state[n] ? 0 : ft[n];
        }
    }
}

// Same DP on 8 columns per AVX2 register (int32 lanes): compares, blends
// and adds; the choice bits go to one byte per (k, 8 columns).
void project_rr_avx2(const int16_t* L, size_t K, size_t N, int thr, int8_t* W, size_t n0, std::vector<uint8_t>& bits) {
    bits.resize(K);
    const __m256i vthr = _mm256_set1_epi32(thr), zero = _mm256_setzero_si256();
    __m256i take = zero, skip = zero;
    for (size_t k = 0; k < K; ++k) {
        const __m256i l = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L + k * N + n0)));
        const __m256i c = _mm256_max_epi32(_mm256_sub_epi32(_mm256_abs_epi32(l), vthr), zero);
        const __m256i f = _mm256_cmpgt_epi32(take, skip);
        const __m256i nt = _mm256_add_epi32(skip, c);
        skip = _mm256_blendv_epi8(skip, take, f);
        take = nt;
        bits[k] = static_cast<uint8_t>(_mm256_movemask_ps(_mm256_castsi256_ps(f)));
    }
    unsigned state = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(take, skip))));
    const __m256i lane_bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128), one = _mm256_set1_epi32(1);
    for (size_t k = K; k-- > 0;) {
        // kept lanes get sign(L) (L > 0 gives 1, else -1), the rest 0
        const __m256i l = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L + k * N + n0)));
        const __m256i keep = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(static_cast<int>(state)), lane_bit),
                                                lane_bit);
        const __m256i sgn = _mm256_or_si256(_mm256_cmpgt_epi32(zero, _mm256_sub_epi32(l, one)), one);  // l <= 0: -1
        const __m256i w32 = _mm256_and_si256(keep, sgn);
        const __m128i w16 = _mm_packs_epi32(_mm256_castsi256_si128(w32), _mm256_extracti128_si256(w32, 1));
        const __m128i w8 = _mm_packs_epi16(w16, w16);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(W + k * N + n0), w8);
        state = ~state & bits[k] & 0xFFu;
    }
}

}  // namespace

void project_rr(const int16_t* L, size_t K, size_t N, int thr, int8_t* W) {
    if (K == 0 || N == 0) return;
    const size_t blocks = N / 8;
    parallel_for_if(K * N >= (size_t{1} << 15), blocks, [&](size_t b0, size_t b1) {
        std::vector<uint8_t> bits;
        for (size_t b = b0; b < b1; ++b) project_rr_avx2(L, K, N, thr, W, b * 8, bits);
    });
    if (blocks * 8 < N) project_rr_scalar(L, K, N, thr, W, blocks * 8, N);
}

std::vector<int32_t> pack_naf31(const int8_t* W, size_t K, size_t N, size_t ldw) {
    const size_t words = (K + 30) / 31;
    std::vector<int32_t> out(words * N, 0);
    for (size_t t = 0; t < words; ++t)
        for (size_t n = 0; n < N; ++n) {
            int64_t v = 0;
            int prev = 0;
            for (size_t i = 0; i < 31 && 31 * t + i < K; ++i) {
                const int w = W[(31 * t + i) * ldw + n];
                if (w < -1 || w > 1) throw std::invalid_argument("pack_naf31: weight outside {-1, 0, 1}");
                if (w != 0 && prev != 0) throw std::invalid_argument("pack_naf31: adjacent nonzeros");
                v += w > 0 ? (int64_t{1} << i) : (w < 0 ? -(int64_t{1} << i) : 0);
                prev = w;
            }
            out[t * N + n] = static_cast<int32_t>(v);
        }
    return out;
}

void unpack_naf31(const int32_t* words, size_t K, size_t N, int8_t* W, size_t ldw) {
    const size_t nw = (K + 30) / 31;
    for (size_t t = 0; t < nw; ++t)
        for (size_t n = 0; n < N; ++n) {
            // NAF by shifts and adds: xh = x >> 1, x3 = x + xh, c = xh ^ x3,
            // positive digits x3 & c, negative digits xh & c.
            const int64_t x = words[t * N + n];
            const int64_t xh = x >= 0 ? x >> 1 : ~((~x) >> 1);
            const int64_t x3 = x + xh, c = xh ^ x3, pos = x3 & c, neg = xh & c;
            for (size_t i = 0; i < 31 && 31 * t + i < K; ++i)
                W[(31 * t + i) * ldw + n] = static_cast<int8_t>(((pos >> i) & 1) - ((neg >> i) & 1));
        }
}

void gemm_pow2_outer(size_t B, size_t K, size_t N, const int8_t* X, size_t ldx, const int8_t* P, size_t ldp,
                     int32_t* C, size_t ldc) {
    for (size_t k = 0; k < K; ++k) std::fill(C + k * ldc, C + k * ldc + N, 0);
    if (B == 0 || K == 0 || N == 0) return;
    constexpr size_t NB = 16, KR = 4;  // 2 vectors of 8 int32 columns, 4 rows of K
    const size_t Np = (N + NB - 1) / NB * NB;
    std::vector<size_t> live;
    for (size_t b = 0; b < B; ++b) {
        bool any = false;
        for (size_t n = 0; n < N && !any; ++n) any = P[b * ldp + n] != 0;
        if (any) live.push_back(b);
    }
    if (live.empty()) return;
    const size_t L = live.size();
    std::vector<int32_t> E(L * Np, 0), S(L * Np, 0);
    for (size_t r = 0; r < L; ++r)
        for (size_t n = 0; n < N; ++n) {
            const int c = P[live[r] * ldp + n];
            if (c < -16 || c > 16) throw std::invalid_argument("gemm_pow2_outer: code outside [-16, 16]");
            E[r * Np + n] = c > 0 ? c - 1 : (c < 0 ? -c - 1 : 0);
            S[r * Np + n] = c > 0 ? 1 : (c < 0 ? -1 : 0);
        }
    const size_t kblocks = (K + KR - 1) / KR;
    parallel_for_if(L * K * N >= (size_t{1} << 18), kblocks, [&](size_t b0, size_t b1) {
        std::vector<int32_t> xs(L * KR);
        for (size_t kb = b0; kb < b1; ++kb) {
            const size_t k0 = kb * KR, kr = std::min(KR, K - k0);
            for (size_t r = 0; r < L; ++r)
                for (size_t i = 0; i < KR; ++i) xs[r * KR + i] = i < kr ? X[live[r] * ldx + k0 + i] : 0;
            for (size_t n0 = 0; n0 < N; n0 += NB) {
                __m256i acc[KR][2];
                for (size_t i = 0; i < KR; ++i) acc[i][0] = acc[i][1] = _mm256_setzero_si256();
                for (size_t r = 0; r < L; ++r) {
                    const int32_t* e = E.data() + r * Np + n0;
                    const int32_t* s = S.data() + r * Np + n0;
                    const __m256i e0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e));
                    const __m256i e1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e + 8));
                    const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
                    const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 8));
                    for (size_t i = 0; i < KR; ++i) {
                        const __m256i x = _mm256_set1_epi32(xs[r * KR + i]);
                        acc[i][0] = _mm256_add_epi32(acc[i][0], _mm256_sign_epi32(_mm256_sllv_epi32(x, e0), s0));
                        acc[i][1] = _mm256_add_epi32(acc[i][1], _mm256_sign_epi32(_mm256_sllv_epi32(x, e1), s1));
                    }
                }
                alignas(32) int32_t tmp[NB];
                const size_t nr = std::min(NB, N - n0);
                for (size_t i = 0; i < kr; ++i) {
                    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), acc[i][0]);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp + 8), acc[i][1]);
                    std::copy(tmp, tmp + nr, C + (k0 + i) * ldc + n0);
                }
            }
        }
    });
}

}  // namespace fast
}  // namespace softaccelnpu
